# M²GRPO → Formation Control Baseline 실행 작업 목록

> **목적**: M²GRPO (arXiv:2604.19404)를 formation control task에서 baseline으로 돌리는 데 필요한 작업을 단계별로 구체화한다.
>
> **선행 자료**: `quick_review/m2grpo-paper-deep-dive.md` (Algorithm 1, 하이퍼파라미터, 약점 분석), `nrpo-research-proposal.md` (8주 계획 전체).
>
> **기본 방침**: M²GRPO 코드가 공개되어 있지 않으므로 deep-dive 문서의 Algorithm 1을 직접 재구현한다. **이 단계에서 Mamba backbone은 쓰지 않는다** — MLP로 먼저 MAGRPO 어드밴티지의 효과를 독립적으로 확인한다. Mamba는 나중에 ablation으로 추가.

---

## 시작 전 결정 사항 (코드 작성 전에 확정할 것)

| # | 결정 항목 | 권장 선택 | 근거 |
|---|-----------|----------|------|
| D1 | **Formation task 종류** | V-formation (N=3) | 가장 단순, 시각적으로 직관적, 논문 Figure로 쓰기 좋음 |
| D2 | **환경 프레임워크** | PettingZoo MPE (`simple_spread`) 또는 자체 작성 2D 환경 | `simple_spread`는 이미 cooperative multi-agent — reward만 교체하면 formation 됨. 빠름 |
| D3 | **Policy network backbone** | MLP (2-layer, hidden 64) | Mamba 빼고 MAGRPO 어드밴티지 효과만 먼저 확인 |
| D4 | **병렬 환경 수 G** | 10 (M²GRPO 원논문 그대로) | 변수 줄이기 |
| D5 | **Episode horizon T** | 100 step | M²GRPO의 T=25는 pursuit용. Formation maintenance는 T=100이 적정 |
| D6 | **에이전트 수 N** | N=3 (먼저), N=5, N=7은 scalability 실험용 | |
| D7 | **Baselines** | MAPPO (필수) + Independent PPO (lower bound) | M²GRPO와 비교하는 메인 기준선 |

> 위 결정 중 하나라도 변경되면 아래 구현 단계의 일부가 달라진다. 코드 작성 전에 확정할 것.

---

## Phase 0 — 환경 · 의존성 설치 (예상 0.5일)

### T0.1 Python 환경 생성

```bash
conda create -n swarm-grpo python=3.10
conda activate swarm-grpo
pip install pettingzoo[mpe] gymnasium torch numpy matplotlib
```

완료 기준: `python -c "import pettingzoo; import torch; print('OK')"` 에러 없음.

### T0.2 기존 MARL 코드베이스 탐색 (선택)

CleanRL 또는 epymarl를 참고 코드로 내려받는다. 처음부터 짜지 않아도 되도록.

- CleanRL MAPPO: https://github.com/vwxyzjn/cleanrl (`cleanrl/mappo_continuous_action.py`)
- 또는 on-policy MARL 구현이 있는 어떤 codebase든 OK

완료 기준: 참고 코드 하나를 선정하고 구조 파악 완료.

### T0.3 GPU/Compute 확인

```bash
python -c "import torch; print(torch.cuda.is_available(), torch.cuda.get_device_name(0))"
```

완료 기준: GPU 사용 가능 확인. 없으면 CPU 모드로 우선 진행 (N=3 실험은 CPU도 가능).

---

## Phase 1 — Formation Control 환경 구현 (예상 1–2일)

이 단계가 전체에서 가장 중요하다. 환경이 잘못 설계되면 이후 모든 실험이 의미 없어진다.

### T1.1 관측 공간 (Observation Space) 설계

각 에이전트 $i$의 관측 $o^i_t$에 무엇을 넣을지 결정한다.

**최소 권장 구성 (N=3 V-formation)**:

```
o^i_t = [
    자기 위치 (x, y),          # 2
    자기 속도 (vx, vy),         # 2
    목표 상대 위치 (Δx, Δy),    # 2  ← formation 목표 오프셋까지의 거리
    이웃 j ≠ i 각각의 상대 위치 (Δx, Δy) × (N-1),  # 2*(N-1)
    이웃 j ≠ i 각각의 상대 속도 (Δvx, Δvy) × (N-1), # 2*(N-1)
]
```

N=3이면 $d = 2+2+2+2\times2+2\times2 = 14$ 차원.

완료 기준: 관측 벡터 구성 문서화 + NumPy 배열로 샘플 출력 확인.

### T1.2 행동 공간 (Action Space) 설계

**연속 행동** 권장 (M²GRPO 원논문과 동일):

```
a^i_t = (force_x, force_y)  ∈ [-1, 1]²
```

- $\tanh$ 출력으로 bounded continuous
- PettingZoo MPE `simple_spread`의 continuous mode 그대로 사용 가능

완료 기준: PettingZoo 환경에서 `env.action_space` 확인.

### T1.3 Reward 함수 설계 — 가장 중요한 결정

V-formation reward의 기본 구성 (3개 항):

$$r^i_t = -\lambda_1 \underbrace{\|p^i_t - p^{i,*}_t\|}_{\text{formation 오차}} - \lambda_2 \underbrace{\mathbb{1}[\text{collision}]}_{\text{충돌 페널티}} + \lambda_3 \underbrace{v_{\text{forward}}^i}_{\text{전진 보상}}$$

| 항 | 수식 | 권장 가중치 | 비고 |
|----|------|------------|------|
| Formation 오차 | $-\|p^i_t - p^{i,*}_t\|_2$ | $\lambda_1 = 1.0$ | $p^{i,*}$: V-formation 목표 위치 |
| 충돌 페널티 | $-5.0 \cdot \mathbb{1}[d_{ij} < d_{\min}]$ | $\lambda_2 = 5.0$ | $d_{\min} = 0.3$ m |
| 전진 보상 | $+v_x^i$ (리더 방향 성분) | $\lambda_3 = 0.1$ | 제자리 최적해 방지 |

> **주의**: 가중치 $\lambda_1, \lambda_2, \lambda_3$는 반드시 sweeping해야 한다. 잘못 설정하면 충돌 회피만 하고 formation은 무시하거나 그 반대가 된다. M²GRPO 원논문도 "small-range pilot sweeps for reward coefficients" 언급 (§III.C).

완료 기준: reward function 코드 작성 + random policy로 reward distribution 확인 (mean, std, min, max).

### T1.4 V-formation 목표 위치 $p^{i,*}$ 정의

예시 (N=3, V-formation, 이동 방향 = +x):

```
leader (i=0):   offset = (0, 0)
follower (i=1): offset = (-1.0, +0.7)   # 뒤 왼쪽
follower (i=2): offset = (-1.0, -0.7)   # 뒤 오른쪽
```

리더가 움직이면 follower의 목표 위치도 리더 기준으로 갱신.

완료 기준: 목표 위치가 환경 좌표계에서 올바르게 계산되는지 시각화로 확인 (matplotlib으로 2D 그림 하나면 충분).

### T1.5 환경 wrapper 작성

```python
class VFormationEnv:
    def __init__(self, n_agents=3, max_steps=100):
        ...
    def reset(self) -> dict[int, np.ndarray]:   # agent_id → obs
        ...
    def step(self, actions: dict) -> tuple:     # (obs, rewards, dones, infos)
        ...
    def render(self):                           # matplotlib 2D 시각화
        ...
```

PettingZoo `simple_spread`를 기반으로 reward만 override하면 빠르다.

완료 기준:
- `env.reset()` → 관측 dict 반환
- `env.step(random_actions)` → reward dict 반환
- 1 episode random rollout 실행 시 에러 없음

---

## Phase 2 — MAPPO Sanity Check (예상 1일)

**이 Phase를 통과하지 못하면 Phase 3으로 넘어가지 않는다.**

환경이 학습 가능한지, reward가 올바른지 확인하는 단계. M²GRPO보다 훨씬 간단한 MAPPO가 먼저 작동해야 한다.

### T2.1 MAPPO baseline 구현 또는 적용

CleanRL 또는 기존 MAPPO 코드에 Phase 1 환경을 연결.

핵심 컴포넌트:
- Shared policy network (MLP: hidden 64, 2 layers)
- Centralized value function (state: 전체 에이전트 관측 concat)
- GAE(λ=0.95), γ=0.99, clip ε=0.2, lr=1e-3, K=10 (PPO inner epochs)

완료 기준: 코드 에러 없이 1 epoch 학습 완료.

### T2.2 MAPPO 학습 실행 (3 seeds)

- 총 학습: 500 episodes (빠른 sanity check)
- 매 50 episodes마다 평균 formation 오차(success metric) 기록

**통과 기준**:
- 학습 곡선이 하강 추세를 보임 (500 ep 안에 formation 오차 50% 이상 감소)
- formation 오차가 random policy 대비 유의미하게 낮아짐

**실패 시 대응**:
- 학습 곡선이 flat → reward 함수 재설계 또는 learning rate 조정
- reward가 NaN → 관측 정규화 추가 (`obs = (obs - mean) / std`)
- 에이전트가 충돌만 반복 → 충돌 페널티 $\lambda_2$ 증가

### T2.3 학습 결과 시각화

- 학습 곡선 (x: episode, y: mean formation error)
- 학습 완료 policy의 trajectory 시각화 (N=3 에이전트 경로 2D plot)

완료 기준: V-formation 모양이 시각적으로 보임.

---

## Phase 3 — MAGRPO 어드밴티지 구현 (예상 1–2일)

M²GRPO의 핵심: critic 없이 G개 병렬 환경의 episodic return을 z-score 정규화.

### T3.1 G개 병렬 환경 롤아웃 구조 설계

```python
# 병렬 환경 G개 생성
envs = [VFormationEnv(n_agents=N, max_steps=T) for _ in range(G)]

# 동시 rollout
def collect_rollouts(policy, envs, G, T):
    trajectories = []
    for j, env in enumerate(envs):
        obs = env.reset()
        episode = []
        for t in range(T):
            actions = {i: policy(obs[i]) for i in range(N)}
            next_obs, rewards, dones, _ = env.step(actions)
            episode.append((obs, actions, rewards))
            obs = next_obs
        trajectories.append(episode)
    return trajectories  # shape: [G][T][N]
```

완료 기준: G=10 병렬 rollout 실행 시 trajectories[j][t][i]로 접근 가능.

### T3.2 MAGRPO 어드밴티지 계산 구현 (식 5)

$$A^i_j = \frac{R^i_j - \bar{R}^i}{\text{Std}_i(R) + \epsilon}$$

- $R^i_j$: 환경 $j$에서 에이전트 $i$의 episodic return (= trajectory의 discounted reward 합)
- $\bar{R}^i = \frac{1}{G}\sum_j R^i_j$: 에이전트 $i$의 G개 환경 평균 return
- $\text{Std}_i(R)$: 같은 G개 환경에 대한 표준편차
- $\epsilon = 10^{-8}$ (numerical stability)

```python
def compute_magrpo_advantages(returns):
    # returns: shape [G, N] — returns[j][i] = R^i_j
    mean_return = returns.mean(axis=0)   # shape [N]
    std_return  = returns.std(axis=0)    # shape [N]
    advantages  = (returns - mean_return) / (std_return + 1e-8)  # shape [G, N]
    return advantages
```

> **주의**: `returns`는 episode-level 합산값 (scalar per episode per agent), step-level 보상이 아님.
> M²GRPO 원논문의 그룹은 "한 에이전트의 G개 환경"이므로 axis=0(환경 축)으로 정규화.

완료 기준: G=10, N=3에서 반환 shape [10, 3], 각 에이전트별 mean ≈ 0, std ≈ 1 확인.

### T3.3 PPO-clip 목적 함수 구현 (식 6)

$$L_i(\theta) = \mathbb{E}_{j,t}\!\left[\min\!\left(\rho^i_{j,t} A^i_j,\; \text{clip}(\rho^i_{j,t}, 1-\epsilon_{\text{clip}}, 1+\epsilon_{\text{clip}}) A^i_j\right)\right]$$

- $\rho^i_{j,t}(\theta) = \frac{\pi_\theta(a^i_{j,t} | o^i_{j,t})}{\pi_{\theta_\text{old}}(a^i_{j,t} | o^i_{j,t})}$ : importance ratio
- $\epsilon_{\text{clip}} = 0.2$
- $A^i_j$: step $t$에서도 **episode-level advantage를 그대로 사용** (M²GRPO 원본 방식)

```python
def ppo_clip_loss(log_probs_new, log_probs_old, advantages, clip_eps=0.2):
    ratio = torch.exp(log_probs_new - log_probs_old)
    clipped = torch.clamp(ratio, 1 - clip_eps, 1 + clip_eps)
    loss = -torch.min(ratio * advantages, clipped * advantages).mean()
    return loss
```

완료 기준: loss 값이 유한수, 역전파 에러 없음.

### T3.4 M²GRPO 전체 학습 루프 조립

```
for episode in range(E):
    # 1. G개 환경에서 동시 rollout (policy_old로)
    trajectories = collect_rollouts(policy_old, envs, G=10, T=100)
    
    # 2. 각 에이전트 × 각 환경의 episodic return 계산
    returns = compute_returns(trajectories, gamma=0.99)  # shape [G, N]
    
    # 3. MAGRPO advantage 계산
    advantages = compute_magrpo_advantages(returns)      # shape [G, N]
    
    # 4. PPO-clip inner loop (K epochs)
    for k in range(K):
        loss = ppo_clip_loss(...)
        optimizer.zero_grad()
        loss.backward()
        optimizer.step()
    
    # 5. policy_old ← policy 업데이트
    policy_old.load_state_dict(policy.state_dict())
    
    # 6. 로깅
    log(episode, mean_return=returns.mean(), formation_error=...)
```

완료 기준: 1000 episodes 학습 에러 없이 완료.

---

## Phase 4 — 하이퍼파라미터 & 학습 실행 (예상 1–2일)

### T4.1 하이퍼파라미터 확정

M²GRPO deep-dive 문서에서 확인된 값 + formation task에 맞게 조정:

| 파라미터 | M²GRPO 원본 | Formation 권장 시작값 | 근거 |
|---------|------------|---------------------|------|
| G (병렬 환경) | 10 | 10 | 그대로 |
| T (episode horizon) | 25 | 100 | formation maintenance는 longer horizon |
| E (총 episodes) | 600 | 1000 | task 난이도 ↑ |
| γ (discount) | 미명시 | 0.99 | 표준값 |
| lr | 1e-3 | 1e-3 | 그대로 |
| clip ε | 0.2 | 0.2 | 그대로 |
| K (inner epochs) | 미명시 | 10 | 표준 PPO 값. 5–20 범위에서 sweep |
| hidden dim | 64 | 64 | 그대로 |
| $\epsilon$ (advantage stab.) | 미명시 | 1e-8 | 표준값 |
| λ₁ (formation reward) | — | 1.0 | sweep 필요 |
| λ₂ (collision penalty) | — | 5.0 | sweep 필요 |
| λ₃ (forward reward) | — | 0.1 | sweep 필요 |

> **본문 확인 필요** 항목 (m2grpo-paper-deep-dive.md §6.3 참조): K, L (history len), group ε 값. 논문에 명시 안 됨 → 위 권장값으로 시작.

### T4.2 본 실험 실행 (3 seeds)

```bash
# seed 0, 1, 2로 각각 실행
python train_m2grpo.py --seed 0 --n_agents 3 --G 10 --T 100 --E 1000
python train_m2grpo.py --seed 1 ...
python train_m2grpo.py --seed 2 ...
```

로깅 항목 (매 episode):
- `mean_episode_return` (전체 에이전트 평균)
- `mean_formation_error` (목표 위치 대비 평균 오차)
- `collision_count` (episode당 충돌 횟수)
- `policy_loss`, `advantage_std`

완료 기준: 1000 episodes × 3 seeds 완료, 학습 곡선 저장.

### T4.3 MAPPO 대비 비교

같은 3 seeds로 MAPPO 실행 후 다음 지표를 비교:

| 지표 | M²GRPO(MLP) | MAPPO | Independent PPO |
|------|------------|-------|-----------------|
| 최종 formation 오차 | ? | baseline | lower bound |
| 수렴 속도 (오차 50% 감소 시점) | ? | baseline | |
| 학습 안정성 (곡선 variance) | ? | baseline | |

> 이 단계에서 M²GRPO가 MAPPO보다 "약간 나은 ~ 비슷함" 수준이면 정상. 크게 나쁘면 구현 버그 의심.

---

## Phase 5 — 결과 검증 및 디버깅 체크리스트

학습이 이상하게 작동할 때 확인할 항목들.

### 학습 곡선이 flat (전혀 개선 없음)
- [ ] reward가 항상 0 또는 상수인지 확인 — `print(rewards)` 1 episode
- [ ] advantage가 모두 0인지 확인 — `Std_i(R) == 0` 이면 모든 환경에서 같은 return이 나오는 것 → 환경 초기화에 다양성 없음
- [ ] learning rate가 너무 작은지 확인 (1e-3 → 3e-3 시도)
- [ ] policy network 출력이 saturated인지 확인 (action이 항상 ±1)

### advantage std가 폭발 (NaN)
- [ ] $\epsilon = 10^{-8}$ 대신 $10^{-6}$ 또는 $10^{-4}$ 시도
- [ ] return 자체가 NaN인지 확인 → reward 함수의 수치 안정성 확인
- [ ] observation을 정규화했는지 확인 (`RunningMeanStd` wrapper)

### 에이전트가 formation 유지 안 하고 제자리에 있음
- [ ] 전진 보상 $\lambda_3$ 증가 (0.1 → 0.5)
- [ ] formation 오차 계산에서 전체 swarm이 이동하는 것을 반영했는지 확인

### M²GRPO가 Independent PPO보다도 나쁜 경우
- [ ] G개 환경에서 advantage 계산 axis 방향 확인 (axis=0이 환경 축인지)
- [ ] old policy update 시점 확인 (K epochs 후에 업데이트하는지)
- [ ] episode-level return 계산에서 discount 적용 여부 확인

---

## Phase 6 — 기록 및 다음 단계 준비 (0.5일)

### T6.1 결과 정리

`results/m2grpo_baseline/` 디렉토리에 저장:
- `learning_curves.png` (3 알고리즘 × 3 seeds, shaded mean±std)
- `hyperparams.json` (사용한 모든 파라미터 기록)
- `checkpoints/` (최종 policy 체크포인트)
- `notes.md` (실험 중 발견한 사항, 예상과 다른 점)

### T6.2 결론 판단 기준

| 결과 | 해석 | 다음 행동 |
|------|------|-----------|
| M²GRPO ≈ MAPPO (±10%) | 정상. MAGRPO advantage 자체는 큰 차이 없음 — formation은 critic이 중요 | NRPO로 진행. M²GRPO를 baseline으로 확정 |
| M²GRPO < MAPPO (>10%) | MAGRPO advantage가 formation에서 오히려 방해? | 구현 버그 여부 먼저 확인 후 → NRPO에서 이 약점을 부각 |
| M²GRPO > MAPPO (>10%) | 좋은 결과. episode-level group advantage도 효과 있음 | NRPO에서 더 개선 가능성 확인 |

### T6.3 NRPO Week 2 준비물 확인

- [ ] 환경 코드 재사용 가능 상태 (Phase 1 코드)
- [ ] MAPPO baseline 코드 재사용 가능 상태 (Phase 2 코드)
- [ ] 학습 곡선 logging 파이프라인 재사용 가능 상태
- [ ] G개 병렬 rollout 코드 재사용 가능 상태 (Phase 3 코드)

위 4개가 모두 ✅이면 NRPO 구현은 Phase 3의 `compute_magrpo_advantages`를 교체하는 것만으로 시작 가능.

---

## 전체 일정 요약

| Phase | 작업 | 예상 기간 | 완료 기준 |
|-------|------|----------|-----------|
| 0 | 환경·의존성 설치 | 0.5일 | `import torch; import pettingzoo` OK |
| 1 | Formation 환경 구현 | 1–2일 | random rollout 에러 없음 + reward 분포 확인 |
| 2 | MAPPO sanity check | 1일 | 학습 곡선 하강 + formation 시각화 |
| 3 | MAGRPO 어드밴티지 + PPO-clip | 1–2일 | 1000 episodes 학습 완료 |
| 4 | 실험 실행 + 비교 | 1–2일 | 3 seeds × 3 algorithms 결과 보유 |
| 5 | 디버깅 | 필요 시 | — |
| 6 | 기록 + NRPO 준비 | 0.5일 | results/ 디렉토리 완성 |
| **합계** | | **5–9일 (1–2주)** | M²GRPO baseline 확정 |

> **2주 버퍼 전략**: Phase 2 MAPPO sanity check에서 막히면 1주 추가. 막히지 않으면 Phase 3–4를 1주 안에 완료 가능.

---

## 참고 수식 요약 (구현 시 대조용)

**MAGRPO Advantage (식 5)**:

$$A^i_j = \frac{R^i_j - \bar{R}^i}{\text{Std}_i(R) + \epsilon}, \quad \bar{R}^i = \frac{1}{G}\sum_{j=1}^{G} R^i_j$$

**PPO-clip Objective (식 6)**:

$$L_i(\theta) = \mathbb{E}_{j,t}\!\left[\min\!\left(\rho^i_{j,t} A^i_j,\; \text{clip}(\rho^i_{j,t}, 1-\epsilon_{\text{clip}}, 1+\epsilon_{\text{clip}}) A^i_j\right)\right]$$

**Episode return**:

$$R^i_j = \sum_{t=0}^{T-1} \gamma^t r^i_{j,t}, \quad \gamma = 0.99$$

> 출처: `quick_review/m2grpo-paper-deep-dive.md` §3.5, §3.6. M²GRPO 원논문 arXiv:2604.19404 §III.B–C.

---

## 다음 단계

이 파일의 Phase 0–6을 완료하면 `nrpo-research-proposal.md`의 **Week 2 (M²GRPO baseline 재현)** 가 완료된 것이다. 이후:

1. Week 3으로 넘어가 NRPO 핵심 구현 시작 (`compute_magrpo_advantages` → `compute_nrpo_advantages`로 교체)
2. 이 파일의 Phase 4.3 비교표를 채워 M²GRPO의 formation task에서의 실제 강약점 파악
3. NRPO 실험에서 M²GRPO는 **주 baseline** 으로 계속 사용
