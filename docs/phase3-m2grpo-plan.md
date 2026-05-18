# Phase 3 작업 계획서 — M²GRPO (MAGRPO) 구현

> **목적**: M²GRPO의 핵심 알고리즘인 MAGRPO 어드밴티지(식 5) + PPO-clip(식 6)을 구현하고,  
> Phase 2에서 확인된 MAPPO baseline 대비 학습 성능을 비교한다.
>
> **선행 자료**:  
> - `docs/m2grpo-formation-baseline-tasks.md` §Phase 3 (T3.1–T3.4)  
> - `docs/quick_review/m2grpo-paper-deep-dive.md` §4 (Algorithm 1)  
> - `docs/m2grpo-group-definition-explained.md` (그룹 정의 해설)
>
> **개발 방식**: TDD — 테스트 먼저 작성 → FAIL 확인 → 구현 → PASS 확인.

---

## 1. 배경 및 목표

### Phase 2에서 확보된 것

| 파일 | 역할 |
|------|------|
| `src/envs/v_formation_env.py` | V-formation 환경 (N=3, obs\_dim=14) |
| `src/algorithms/mappo.py` | `SharedActor` + `MAPPO` (centralized critic + GAE) |
| `src/utils/running_stats.py` | `RunningMeanStd` (관측 정규화) |
| `src/train_mappo.py` | 단일 env 롤아웃 + 학습 루프 |

### Phase 3에서 새로 만들 것

| 파일 | 역할 |
|------|------|
| `src/utils/parallel_envs.py` | G개 환경 병렬 롤아웃 수집 |
| `src/algorithms/m2grpo.py` | MAGRPO 어드밴티지 + PPO-clip 학습 (critic-free) |
| `src/train_m2grpo.py` | M²GRPO 전체 학습 루프 |
| `tests/test_m2grpo.py` | TDD 테스트 스위트 |

### 최종 완료 기준

1. **정확성**: `pytest tests/test_m2grpo.py` 전체 통과.  
2. **학습 성능**: 1000 episodes × 3 seeds에서 formation error **50% 이상 감소**.  
3. **비교 결과**: MAPPO 대비 수렴 속도/최종 성능 비교표 작성.

---

## 2. M²GRPO 핵심 수식 (구현 대조용)

### 식 (5) — MAGRPO 어드밴티지

$$A^i_j = \frac{R^i_j - \bar{R}^i}{\mathrm{Std}_i(R) + \epsilon}$$

| 기호 | 의미 |
|------|------|
| $R^i_j$ | 에이전트 $i$가 환경 $j$에서 한 에피소드 동안 얻은 discounted return: $\sum_{t=0}^{T-1} \gamma^t r^i_{j,t}$ |
| $\bar{R}^i = \frac{1}{G}\sum_{j=1}^G R^i_j$ | 에이전트 $i$의 **G개 환경 평균** (같은 열, 다른 행) |
| $\mathrm{Std}_i(R)$ | 같은 G개 환경의 표준편차 |
| $\epsilon$ | 수치 안정성 상수 ($10^{-8}$) |

> **핵심**: 그룹 = "같은 에이전트 $i$의 G개 병렬 환경" (열 방향 정규화, NOT 에이전트 간 비교).  
> 에이전트 간 비교는 NRPO에서 한다.

### 식 (6) — MAGRPO PPO-clip 목적 함수

$$L_i(\theta) = \mathbb{E}_{j,t}\!\left[\min\!\left(\rho^i_{j,t}\, A^i_j,\;\mathrm{clip}(\rho^i_{j,t}, 1{-}\epsilon_\text{clip}, 1{+}\epsilon_\text{clip})\, A^i_j\right)\right]$$

- $\rho^i_{j,t} = \pi_\theta(a^i_{j,t} | o^i_{j,t}) / \pi_{\theta_\text{old}}(a^i_{j,t} | o^i_{j,t})$  
- **episode-level advantage $A^i_j$를 모든 step $t$에 동일하게 사용** — step별 다른 advantage 없음.

### 에피소드 return

$$R^i_j = \sum_{t=0}^{T-1} \gamma^t r^i_{j,t}, \quad \gamma = 0.99$$

---

## 3. 하이퍼파라미터

| 파라미터 | 값 | 출처 |
|----------|-----|------|
| G (병렬 환경 수) | 10 | M²GRPO 원논문 §III.D |
| T (episode horizon) | 100 | Phase 2와 동일 (원논문 T=25는 pursuit용) |
| γ (discount) | 0.99 | 표준값 |
| clip ε | 0.2 | 원논문 |
| lr | 1e-3 | 원논문 |
| K (inner epochs) | 4 | M²GRPO 원논문 K 미명시 → MAPPO와 동일하게 시작 |
| hidden dim | 64 | 원논문 §III.D |
| ε (advantage 안정화) | 1e-8 | 표준값 |
| reward\_scale | 0.1 | Phase 2에서 확정 (SNR 개선) |
| log\_std 초기값 | -0.5 | Phase 2에서 확정 |
| max\_grad\_norm | 0.5 | Phase 2와 동일 |
| n\_episodes | 1000 | 원논문 E=600, formation은 horizon 길어 증가 |

---

## 4. 파일별 구현 명세

### 4.1 `src/utils/parallel_envs.py`

G개 환경에서 동시 rollout을 수집한다.

```python
def collect_parallel_rollouts(
    policy: SharedActor,
    envs: list[VFormationEnv],   # len = G
    obs_rms: RunningMeanStd | None,
    device: torch.device,
) -> dict:
    """
    returns:
        returns    np.ndarray [G, N]   discounted episodic return
        obs        np.ndarray [G, T, N, obs_dim]
        actions    np.ndarray [G, T, N, act_dim]   raw (un-clamped)
        log_probs  np.ndarray [G, T, N]             old log_prob
        formation_errors  list[float]  mean error per env
    """
```

**설계 결정**:
- 각 환경은 독립적으로 (순차) rollout. N=3, T=100이면 G×T×N = 3000 step으로 빠름.
- `reward_scale` 적용 후 return 계산.
- obs 정규화: raw obs → `obs_rms.normalize()` → 정책 입력. raw obs는 `obs_rms.update()`용으로 별도 보관.

### 4.2 `src/algorithms/m2grpo.py`

```python
def compute_episode_returns(
    rewards: np.ndarray,  # [T, N]
    gamma: float,
) -> np.ndarray:           # [N]  R^i = Σ γ^t r^i_t
    ...

def compute_magrpo_advantages(
    returns: np.ndarray,  # [G, N]  returns[j, i] = R^i_j
    eps: float = 1e-8,
) -> np.ndarray:           # [G, N]  A[j, i] = (R^i_j - mean_i) / (std_i + eps)
    # axis=0으로 정규화: 에이전트별 G개 환경을 그룹으로
    ...

class M2GRPO:
    def __init__(self, obs_dim, act_dim, n_agents, ...):
        self.actor = SharedActor(obs_dim, act_dim)  # MAPPO의 것 재사용
        self.optimizer = torch.optim.Adam(...)

    def update(self, buffer: dict) -> dict:
        """
        buffer keys:
          obs        [G, T, N, obs_dim]
          actions    [G, T, N, act_dim]   raw
          log_probs  [G, T, N]            old
          advantages [G, N]               episode-level
        """
        # K inner epochs
        # episode-level A^i_j를 모든 step t에 broadcast해서 PPO-clip 적용
        ...
```

**설계 결정**:
- `SharedActor`는 `mappo.py`에서 import해서 재사용 (코드 중복 없이).
- Critic 없음 (M²GRPO의 핵심 특징).
- 단일 옵티마이저 (critic 없으므로 분리 불필요).

### 4.3 `src/train_m2grpo.py`

```
for episode in range(n_episodes):
    1. G개 환경 병렬 rollout (policy_old로)
    2. 각 env × 각 agent의 discounted return 계산 [G, N]
    3. MAGRPO advantage 계산 (열 방향 z-score) [G, N]
    4. PPO-clip inner loop (K epochs)
    5. policy_old ← policy
    6. 로깅 (TensorBoard + stdout)
```

MAPPO 학습 스크립트와 동일한 인터페이스:
- `--seed`, `--n_episodes`, `--reward_scale`, `--G`, `--n_epochs`, `--save_dir`
- 결과 저장: `results/m2grpo_baseline/m2grpo/seed_{N}/`

---

## 5. TDD 작업 목록

각 작업은 **테스트 먼저 → FAIL → 구현 → PASS** 순서로 진행한다.

### T3.1 에피소드 return 계산

**테스트 대상**: `compute_episode_returns(rewards, gamma)`

```python
def test_episode_returns_single_agent():
    # r = [1, 1, 1], γ = 0.9 → R = 1 + 0.9 + 0.81 = 2.71
    rewards = np.array([[1.0], [1.0], [1.0]])  # [T=3, N=1]
    R = compute_episode_returns(rewards, gamma=0.9)
    assert abs(R[0] - 2.71) < 1e-5

def test_episode_returns_multi_agent():
    # N=3, T=2, 각 에이전트 독립 누산
    rewards = np.array([[1.0, 2.0, 0.0], [0.5, 0.5, 1.0]])  # [T=2, N=3]
    R = compute_episode_returns(rewards, gamma=0.99)
    assert R.shape == (3,)
    assert abs(R[0] - (1.0 + 0.99 * 0.5)) < 1e-5
```

완료 기준: 2개 테스트 PASS.

### T3.2 MAGRPO 어드밴티지 계산

**테스트 대상**: `compute_magrpo_advantages(returns)`

```python
def test_magrpo_advantages_shape():
    returns = np.random.randn(10, 3)   # [G=10, N=3]
    adv = compute_magrpo_advantages(returns)
    assert adv.shape == (10, 3)

def test_magrpo_advantages_per_agent_normalized():
    # 각 에이전트별로 mean ≈ 0, std ≈ 1
    returns = np.random.randn(10, 3)
    adv = compute_magrpo_advantages(returns)
    assert abs(adv[:, 0].mean()) < 1e-5   # agent 0 mean ≈ 0
    assert abs(adv[:, 1].mean()) < 1e-5   # agent 1 mean ≈ 0
    assert abs(adv[:, 0].std() - 1.0) < 0.1  # std ≈ 1

def test_magrpo_advantages_axis_direction():
    # 열(에이전트) 방향 정규화: 각 행(환경)의 합은 ≠ 0이어도 됨
    # 에이전트 0이 모든 환경에서 동일한 return → advantage = 0
    returns = np.array([[1.0, 2.0, 3.0]] * 10, dtype=np.float32)  # [G=10, N=3]
    returns[:, 0] = 5.0   # agent 0은 항상 같은 return
    adv = compute_magrpo_advantages(returns)
    # agent 0의 std=0 → advantage ≈ 0
    assert (np.abs(adv[:, 0]) < 1e-3).all()
    # agent 1, 2는 std > 0 → advantage 변화 있음
    assert adv[:, 1].std() > 0.01
```

완료 기준: 3개 테스트 PASS.

### T3.3 PPO-clip forward + backward

**테스트 대상**: `M2GRPO.update()` 1 iteration

```python
def test_m2grpo_update_returns_finite_losses():
    # 랜덤 buffer로 update 1회 → loss가 유한수
    agent = M2GRPO(obs_dim=14, act_dim=2, n_agents=3, G=10, n_epochs=2)
    buffer = make_random_buffer(G=10, T=100, N=3, obs_dim=14, act_dim=2)
    stats = agent.update(buffer)
    assert np.isfinite(stats["actor_loss"])
    assert np.isfinite(stats["entropy"])

def test_m2grpo_episode_advantage_broadcast_to_steps():
    # episode-level advantage [G, N]가 step [G, T, N]에 broadcast되는지
    # → actor_loss 계산 중 shape mismatch 없음
    agent = M2GRPO(obs_dim=14, act_dim=2, n_agents=3, G=5, n_epochs=1)
    buffer = make_random_buffer(G=5, T=10, N=3, obs_dim=14, act_dim=2)
    # exception이 없으면 broadcast 성공
    agent.update(buffer)

def test_m2grpo_actor_parameters_change_after_update():
    # 파라미터가 실제로 업데이트되는지
    agent = M2GRPO(obs_dim=14, act_dim=2, n_agents=3, G=10, n_epochs=4)
    params_before = [p.clone() for p in agent.actor.parameters()]
    buffer = make_random_buffer(G=10, T=100, N=3, obs_dim=14, act_dim=2)
    agent.update(buffer)
    params_after = list(agent.actor.parameters())
    changed = any(not torch.equal(b, a) for b, a in zip(params_before, params_after))
    assert changed
```

완료 기준: 3개 테스트 PASS.

### T3.4 병렬 환경 rollout

**테스트 대상**: `collect_parallel_rollouts()`

```python
def test_parallel_rollout_shapes():
    # G=5, T=10, N=3 → buffer shape 확인
    envs = [VFormationEnv(n_agents=3, max_steps=10, seed=s) for s in range(5)]
    actor = SharedActor(obs_dim=14, act_dim=2)
    buf = collect_parallel_rollouts(actor, envs, obs_rms=None, device=torch.device("cpu"))
    assert buf["returns"].shape == (5, 3)       # [G, N]
    assert buf["obs"].shape == (5, 10, 3, 14)   # [G, T, N, obs_dim]
    assert buf["actions"].shape == (5, 10, 3, 2)

def test_parallel_rollout_returns_finite():
    envs = [VFormationEnv(n_agents=3, max_steps=10, seed=s) for s in range(3)]
    actor = SharedActor(obs_dim=14, act_dim=2)
    buf = collect_parallel_rollouts(actor, envs, obs_rms=None, device=torch.device("cpu"))
    assert np.isfinite(buf["returns"]).all()
```

완료 기준: 2개 테스트 PASS.

### T3.5 전체 학습 루프 smoke test

**테스트 대상**: `train_m2grpo.py` 50 episodes 실행

```python
def test_m2grpo_training_smoke():
    # 50 episodes 학습 → crash 없이 완료, loss 유한
    result = subprocess.run(
        ["python", "src/train_m2grpo.py", "--n_episodes", "50", "--seed", "0",
         "--G", "3", "--save_dir", "/tmp/test_m2grpo"],
        capture_output=True, timeout=120
    )
    assert result.returncode == 0
```

완료 기준: 1개 테스트 PASS.

---

## 6. 비교 실험 계획

Phase 3 완료 후 MAPPO vs M²GRPO를 같은 조건에서 비교한다.

### 실험 명령어

```bash
# M²GRPO 3 seeds
docker compose run --rm swarm-grpo bash -c \
  "for seed in 0 1 2; do python src/train_m2grpo.py --seed \$seed --n_episodes 1000; done"

# MAPPO 3 seeds (Phase 2 결과 재사용 가능, 필요 시 재실행)
docker compose run --rm swarm-grpo bash -c \
  "for seed in 0 1 2; do python src/train_mappo.py --seed \$seed --n_episodes 1000; done"
```

### 비교 지표

| 지표 | MAPPO | M²GRPO | 기대 |
|------|-------|--------|------|
| 최종 formation error (ep1000) | Phase 2 결과 | 측정 | 비슷하거나 약간 열위 (episode-level advantage 한계) |
| 50% 감소 달성 episode | Phase 2 결과 | 측정 | 비슷하거나 느림 |
| 학습 곡선 안정성 (variance) | — | — | critic-free라 더 높을 수 있음 |
| collision count | — | — | — |

> **예상**: M²GRPO가 MAPPO 대비 비슷하거나 약간 열위. critic-free로 baseline variance가 크고,  
> episode-level advantage는 step-level credit을 제공 못 함. 이것이 NRPO의 동기가 된다.

### 결과 저장 경로

```
results/m2grpo_baseline/
├── mappo/seed_{0,1,2}/       ← Phase 2 결과 (이미 있음)
└── m2grpo/seed_{0,1,2}/
    ├── learning_curve.png
    ├── trajectory.png
    └── checkpoints/final.pt
```

---

## 7. 작업 순서 요약

```
Day 1 (오전)  T3.1 + T3.2: return 계산 + advantage 함수 TDD
Day 1 (오후)  T3.3: M2GRPO.update() TDD + m2grpo.py 구현
Day 2 (오전)  T3.4: parallel_envs.py TDD + 구현
Day 2 (오후)  T3.5: train_m2grpo.py smoke test + 구현
Day 3         실험 실행 (3 seeds × 1000 episodes) + 비교표 작성
```

---

## 8. 주의사항

1. **episode-level advantage broadcast**: `A^i_j` [G, N]을 T step에 걸쳐 반복 적용. PyTorch에서 `adv[:, None, :].expand(G, T, N)`으로 broadcast.

2. **그룹 정규화 axis**: `axis=0` (환경 축). `axis=1` (에이전트 축)로 잘못 쓰면 NRPO 수식이 됨 — 테스트로 반드시 검증.

3. **Std=0 예외 처리**: G=10 환경에서 return이 모두 같으면 Std=0 → advantage=0. `ε=1e-8`로 처리.

4. **raw action log_prob**: Phase 2 Fix 4와 동일하게 `sample()` 후 clamp 없이 log_prob 계산.

5. **obs_rms 업데이트 타이밍**: 모든 G개 환경 rollout 완료 후 `obs_rms.update(raw_obs)`를 한 번에 수행.

6. **MAPPO SharedActor 재사용**: `from src.algorithms.mappo import SharedActor` — 동일 아키텍처 (hidden=64, 직교 초기화, log_std=-0.5).

---

## 9. 다음 단계

Phase 3 완료 (M²GRPO 3 seeds PASS) 후:

- **Phase 4 준비**: MAPPO vs M²GRPO 비교표를 채워 각각의 강약점 파악.
- **NRPO 진입 신호**: M²GRPO의 episode-level advantage 한계 (형성 오차 감소가 MAPPO보다 느리거나 불안정)가 실험으로 드러나면 NRPO의 step-level + cross-agent baseline 필요성이 실증된다.
- **Week 3 시작**: `compute_magrpo_advantages()` → `compute_nrpo_advantages()`로 교체.
