# Phase 4 작업 계획서 — NRPO 구현

> **목적**: NRPO(Neighbor-Relative Policy Optimization)를 구현하고  
> MAPPO / M²GRPO 대비 sample efficiency를 비교한다.
>
> **선행 자료**:  
> - `docs/nrpo-research-proposal.md` §1 (핵심 수식), §3 (Week 3 계획)  
> - `docs/nrpo-laplacian-proof.md` (Graph Laplacian 동치 증명)  
> - `docs/experiment-report-phase2-3.md` §5 (NRPO 동기)
>
> **개발 방식**: TDD — 테스트 먼저 → FAIL → 구현 → PASS.

---

## 1. NRPO와 M²GRPO의 차이 한눈에

| 항목 | M²GRPO | NRPO |
|------|--------|------|
| **그룹 정의** | 에이전트 $i$의 G개 병렬 환경 | 환경 $j$, step $t$의 이웃 에이전트 $\mathcal{N}(i)$ |
| **비교 방향** | 행렬의 열 (자기 자신 × 환경, axis=0) | 행렬의 행 (에이전트 × 이웃, axis=-1) |
| **시간 해상도** | Episode-level $R^i_j$ | Step-level $r^i_{j,t}$ |
| **Critic** | 없음 | 없음 |
| **Baseline** | 과거 자기 평균 return | 현재 step 이웃 즉시 보상 평균 |
| **Advantage shape** | `[G, N]` → broadcast → `[G, T, N]` | `[G, T, N]` (broadcast 불필요) |
| **Graph 연결** | 없음 | Graph Laplacian $L_{rw}$와 수식 동치 |

---

## 2. NRPO 핵심 수식

$$\boxed{A^i_{j,t} = \frac{r^i_{j,t} - \mu^{\mathcal{N}(i)}_{j,t}}{\sigma^{\mathcal{N}(i)}_{j,t} + \epsilon}}$$

| 기호 | 의미 |
|------|------|
| $r^i_{j,t}$ | 환경 $j$, step $t$에서 에이전트 $i$의 **즉시 보상** |
| $\mathcal{N}(i)$ | 에이전트 $i$의 이웃 집합 (1차 구현: full graph) |
| $\mu^{\mathcal{N}(i)}_{j,t} = \frac{1}{\|\mathcal{N}(i)\|}\sum_{k \in \mathcal{N}(i)} r^k_{j,t}$ | 이웃들의 즉시 보상 평균 |
| $\sigma^{\mathcal{N}(i)}_{j,t}$ | 이웃들의 즉시 보상 표준편차 |
| $\epsilon$ | 수치 안정성 상수 ($10^{-8}$) |

### Graph Laplacian 동치 (분자)

Full graph에서 분자 $(r^i - \mu^{\mathcal{N}(i)})$는 정규화 라플라시안의 $i$번째 원소와 동치:

$$r^i_{j,t} - \mu^{\mathcal{N}(i)}_{j,t} = (L_{rw}\, \mathbf{r}_{j,t})_i, \quad L_{rw} = I - D^{-1}A$$

N=3 full graph에서 각 에이전트의 분자를 직접 계산하면:

| 에이전트 | 분자 | 의미 |
|--------|------|------|
| $i=0$ (Leader) | $r^0 - \frac{r^1+r^2}{2}$ | 리더가 팔로워 평균보다 잘했는가 |
| $i=1$ (Follower 1) | $r^1 - \frac{r^0+r^2}{2}$ | F1이 리더·F2 평균보다 잘했는가 |
| $i=2$ (Follower 2) | $r^2 - \frac{r^0+r^1}{2}$ | F2가 리더·F1 평균보다 잘했는가 |

> **증명**: `docs/nrpo-laplacian-proof.md` 전체 참조.

---

## 3. 이웃 정의 전략

### 3.1 1차 구현: Full graph

모든 에이전트가 서로 이웃. N=3에서 각 에이전트의 이웃 수 = 2.

```
     Leader (0)
    /         \
Follower1(1) - Follower2(2)
```

인접 행렬:
```
A = [[0, 1, 1],
     [1, 0, 1],
     [1, 1, 0]]
```

**장점**: 구현 가장 단순. N=3에서 k-NN(k=2)과 동일.  
**주의**: 이웃 2개 → std 계산 표본 크기 작음 → ε로 처리.

### 3.2 Ablation용 이웃 정의 (향후 실험)

`make_neighbor_graph(n_agents, graph_type)` 인터페이스로 교체 가능하게 설계.

| `graph_type` | 설명 | 이웃 수 | 실험 주차 |
|------------|------|--------|---------|
| `'full'` | 모든 에이전트 연결 | N-1 | **Week 3 (1차)** |
| `'role'` | V-formation 역할 기반: 리더↔팔로워만 | 1–2 | Week 6 Ablation 1 |
| `'ring'` | 순환 연결 (i↔i±1) | 2 | Week 6 Ablation 1 |
| `'knn'` | 거리 기반 k-NN (k=2) | k | Week 6 Ablation 1 |

> N=3 full graph에서 `'full'`, `'ring'`, `'knn'`(k=2)은 모두 동일한 이웃 집합이므로, ablation은 N=5 이상에서 의미가 생긴다.

---

## 4. 파일 변경 명세

### 4.1 `src/utils/parallel_envs.py` — 수정 (backward compatible)

**문제**: 현재 버퍼에 step-level rewards `[G, T, N]`이 없음.  
M²GRPO는 episode return `[G, N]`만 쓰지만, NRPO는 즉시 보상 `[G, T, N]`이 필요.

**수정**: `"rewards"` 키 추가 (기존 `"returns"` 유지).

```python
return {
    "returns":  returns,      # [G, N]  기존 — M²GRPO용
    "rewards":  all_rewards,  # [G, T, N] 추가 — NRPO용 ← NEW
    "obs":      all_obs,
    "raw_obs":  all_raw_obs,
    "actions":  all_actions,
    "log_probs": all_log_probs,
    "formation_errors": formation_errors,
}
```

### 4.2 `src/algorithms/nrpo.py` — 신규

```python
def make_neighbor_graph(
    n_agents: int,
    graph_type: str = 'full',
) -> np.ndarray:              # [N, N]  adjacency matrix (0/1, no self-loops)
    ...

def compute_nrpo_advantages(
    rewards: np.ndarray,        # [G, T, N]  step-level (reward_scale 적용 후)
    neighbor_graph: np.ndarray, # [N, N]
    eps: float = 1e-8,
) -> np.ndarray:                # [G, T, N]
    """
    For each (j, t, i):
      neighbors k ∈ N(i)
      μ = mean(r^k_{j,t} for k in N(i))
      σ = std (r^k_{j,t} for k in N(i))
      A^i_{j,t} = (r^i_{j,t} - μ) / (σ + ε)
    """
    ...

class NRPO:
    """Critic-free NRPO: neighbor-relative step-level advantage + PPO-clip."""
    def __init__(self, obs_dim, act_dim, n_agents, neighbor_graph, G=10, ...):
        self.actor = SharedActor(obs_dim, act_dim)   # MAPPO/M²GRPO와 동일 재사용
        self.neighbor_graph = neighbor_graph
        # Critic 없음

    def update(self, buffer: dict) -> dict:
        """
        buffer keys:
          obs         [G, T, N, obs_dim]
          actions     [G, T, N, act_dim]   raw
          log_probs   [G, T, N]            old
          advantages  [G, T, N]            step-level NRPO (broadcast 불필요)
        """
        ...
```

**설계 결정**:
- `SharedActor`는 `mappo.py`에서 import 재사용 (M²GRPO와 동일).
- `NRPO.update()` 내부 구조는 `M2GRPO.update()`와 거의 동일하지만, advantages가 이미 `[G, T, N]`이므로 `unsqueeze + expand` 없음.
- `make_neighbor_graph`를 분리 함수로 두어 ablation 시 교체 용이.

### 4.3 `src/train_nrpo.py` — 신규

```
for episode in range(n_episodes):
    1. G개 환경 병렬 rollout → rewards [G, T, N], obs [G, T, N, D], ...
    2. obs_rms 업데이트
    3. NRPO advantage 계산 (step-level, axis=-1 이웃) [G, T, N]
    4. PPO-clip inner loop (K epochs)
    5. 로깅 (TensorBoard + stdout)
```

`train_m2grpo.py`와 동일한 인터페이스:
- `--seed`, `--n_episodes`, `--G`, `--n_epochs`, `--reward_scale`, `--save_dir`
- 추가: `--graph_type` (기본 `'full'`, ablation용)
- 결과 저장: `results/nrpo/seed_{N}/`

---

## 5. TDD 작업 목록

각 작업은 **테스트 먼저 → FAIL → 구현 → PASS** 순서.

### T4.1 이웃 그래프 생성

**테스트 대상**: `make_neighbor_graph(n_agents, graph_type)`

```python
def test_full_graph_shape_and_values():
    g = make_neighbor_graph(3, 'full')
    assert g.shape == (3, 3)
    np.testing.assert_array_equal(np.diag(g), [0, 0, 0])   # 자기 자신은 이웃 아님
    np.testing.assert_array_equal(g - np.diag(np.diag(g)), # 대각 제외 전부 1
                                   np.ones((3,3)) - np.eye(3))

def test_full_graph_symmetric():
    g = make_neighbor_graph(5, 'full')
    np.testing.assert_array_equal(g, g.T)

def test_full_graph_n3_neighbor_count():
    g = make_neighbor_graph(3, 'full')
    for i in range(3):
        assert g[i].sum() == 2   # N=3에서 각 에이전트의 이웃 수 = 2
```

완료 기준: 3개 PASS.

### T4.2 NRPO 어드밴티지 계산

**테스트 대상**: `compute_nrpo_advantages(rewards, neighbor_graph)`

```python
def test_nrpo_output_shape():
    rewards = np.random.randn(10, 100, 3).astype(np.float32)  # [G, T, N]
    graph = make_neighbor_graph(3, 'full')
    adv = compute_nrpo_advantages(rewards, graph)
    assert adv.shape == (10, 100, 3)

def test_nrpo_step_level_not_episode_level():
    """step-level: 같은 (j, t)에서 에이전트 간 비교. episode 누산값 사용 안 함."""
    # 환경 j=0에서 step t=0: agents [1.0, 2.0, 4.0]
    # 환경 j=0에서 step t=1: agents [0.0, 0.0, 0.0]
    rewards = np.zeros((1, 2, 3), dtype=np.float32)
    rewards[0, 0] = [1.0, 2.0, 4.0]
    rewards[0, 1] = [0.0, 0.0, 0.0]
    graph = make_neighbor_graph(3, 'full')
    adv = compute_nrpo_advantages(rewards, graph, eps=0.0)
    # t=1: all rewards 0 → std=0 → advantage=0/(0+0)=0/eps → 0
    assert (np.abs(adv[0, 1]) < 1e-3).all()

def test_nrpo_numerator_equals_graph_laplacian():
    """핵심 이론 검증: 분자 r^i - μ^N(i) = (L_rw r)_i (full graph N=3).

    r = [1, 2, 4] 일 때 (L_rw r):
      agent 0: 1 - (2+4)/2 = -2.0
      agent 1: 2 - (1+4)/2 = -0.5
      agent 2: 4 - (1+2)/2 = +2.5
    """
    rewards = np.array([[[1.0, 2.0, 4.0]]], dtype=np.float32)  # [G=1, T=1, N=3]
    graph   = make_neighbor_graph(3, 'full')
    # eps=0이면 분모 = std만, std > 0인 케이스 선택
    adv = compute_nrpo_advantages(rewards, graph, eps=0.0)
    # std([2,4])=1.0, std([1,4])=1.5, std([1,2])=0.5
    assert abs(adv[0, 0, 0] - (-2.0 / 1.0)) < 1e-5    # -2.0
    assert abs(adv[0, 0, 1] - (-0.5 / 1.5)) < 1e-4    # -0.333
    assert abs(adv[0, 0, 2] - ( 2.5 / 0.5)) < 1e-5    # +5.0

def test_nrpo_axis_different_from_magrpo():
    """NRPO는 에이전트 축(이웃) 비교, M²GRPO는 환경 축 비교임을 검증.

    모든 에이전트가 동일 보상 → NRPO advantage ≈ 0 (이웃과 차이 없음).
    (M²GRPO는 이 경우 std_env가 크면 0이 아닐 수 있음.)
    """
    # 모든 에이전트가 모든 (j, t)에서 동일 보상
    rewards = np.ones((5, 10, 3), dtype=np.float32)
    graph = make_neighbor_graph(3, 'full')
    adv = compute_nrpo_advantages(rewards, graph, eps=1e-8)
    assert (np.abs(adv) < 1e-3).all()

def test_nrpo_std_zero_handled():
    """이웃 보상이 모두 같으면 std=0 → NaN 없이 advantage=0."""
    rewards = np.array([[[1.0, 3.0, 3.0]]], dtype=np.float32)  # agent 1,2 동일
    graph = make_neighbor_graph(3, 'full')
    adv = compute_nrpo_advantages(rewards, graph, eps=1e-8)
    assert np.isfinite(adv).all()
    # agent 0: neighbors = {1,2}, r=[3,3], std=0 → advantage≈0
    assert abs(adv[0, 0, 0]) < 1e-3
```

완료 기준: 5개 PASS.

### T4.3 `collect_parallel_rollouts` rewards 키 추가

**테스트 대상**: 수정된 `parallel_envs.py`

```python
def test_rollout_buffer_has_rewards_key():
    """버퍼에 step-level rewards [G, T, N] 키가 존재한다."""
    envs = [VFormationEnv(n_agents=3, max_steps=10, seed=s) for s in range(3)]
    actor = SharedActor(obs_dim=14, act_dim=2)
    buf = collect_parallel_rollouts(actor, envs, obs_rms=None,
                                    device=torch.device("cpu"))
    assert "rewards" in buf
    assert buf["rewards"].shape == (3, 10, 3)  # [G, T, N]

def test_rollout_rewards_consistent_with_returns():
    """rewards [G, T, N]을 discount 누산하면 returns [G, N]과 일치한다."""
    G, T, N = 3, 10, 3
    envs = [VFormationEnv(n_agents=N, max_steps=T, seed=s) for s in range(G)]
    actor = SharedActor(obs_dim=14, act_dim=2)
    buf = collect_parallel_rollouts(actor, envs, obs_rms=None,
                                    device=torch.device("cpu"),
                                    gamma=0.99)
    for j in range(G):
        R_manual = compute_episode_returns(buf["rewards"][j], gamma=0.99)
        np.testing.assert_allclose(R_manual, buf["returns"][j], rtol=1e-5)
```

완료 기준: 2개 PASS.

### T4.4 `NRPO.update()`

**테스트 대상**: `NRPO.update(buffer)`

```python
def test_nrpo_update_returns_finite_losses():
    graph = make_neighbor_graph(3, 'full')
    agent = NRPO(obs_dim=14, act_dim=2, n_agents=3,
                 neighbor_graph=graph, G=10, n_epochs=2)
    buf = make_nrpo_buffer(G=10, T=100, N=3, obs_dim=14, act_dim=2)
    stats = agent.update(buf)
    assert np.isfinite(stats["actor_loss"])
    assert np.isfinite(stats["entropy"])

def test_nrpo_no_advantage_broadcast():
    """NRPO advantages는 [G, T, N]으로 이미 step-level — broadcast 없이 직접 사용."""
    graph = make_neighbor_graph(3, 'full')
    agent = NRPO(obs_dim=14, act_dim=2, n_agents=3,
                 neighbor_graph=graph, G=5, n_epochs=1)
    buf = make_nrpo_buffer(G=5, T=10, N=3, obs_dim=14, act_dim=2)
    # advantages shape이 [G, T, N]이어야 하며 exception 없이 통과
    assert buf["advantages"].shape == (5, 10, 3)
    agent.update(buf)

def test_nrpo_actor_parameters_change():
    graph = make_neighbor_graph(3, 'full')
    agent = NRPO(obs_dim=14, act_dim=2, n_agents=3,
                 neighbor_graph=graph, G=10, n_epochs=4)
    params_before = [p.clone() for p in agent.actor.parameters()]
    buf = make_nrpo_buffer(G=10, T=100, N=3, obs_dim=14, act_dim=2)
    agent.update(buf)
    changed = any(not torch.equal(b, a)
                  for b, a in zip(params_before, agent.actor.parameters()))
    assert changed

def test_nrpo_no_critic():
    graph = make_neighbor_graph(3, 'full')
    agent = NRPO(obs_dim=14, act_dim=2, n_agents=3, neighbor_graph=graph)
    assert not hasattr(agent, "critic")
```

완료 기준: 4개 PASS.

### T4.5 전체 학습 루프 smoke test

```python
def test_nrpo_training_smoke(tmp_path):
    result = subprocess.run(
        [sys.executable, "src/train_nrpo.py",
         "--n_episodes", "50", "--seed", "0",
         "--G", "3", "--save_dir", str(tmp_path / "smoke_nrpo")],
        capture_output=True, timeout=180,
        cwd=os.path.dirname(os.path.abspath(__file__)) + "/..",
    )
    assert result.returncode == 0, result.stderr.decode()[-2000:]
```

완료 기준: 1개 PASS.

---

## 6. 수치 안정성 분석 (N=3 full graph)

N=3 full graph에서 이웃 수 = 2이므로, std 계산 시 표본 크기가 작다.

**최악 케이스**: 두 이웃의 보상이 동일할 때 → $\sigma = 0$ → 분모 = $\epsilon = 10^{-8}$

이 경우 advantage 크기가 폭발할 수 있다. 두 가지 방어 장치:
1. `ε = 1e-8` — 분모 0 방지 (기존 코드와 동일)
2. PPO update 내 `log_ratio.clamp(-5, 5)` — ratio explosion 방지 (기존 코드 유지)

**일반 케이스** (두 이웃 보상이 다를 때):
- formation 보상 scale 기준: 한 step에서 보상 차이 ≈ 0.5–1.0m × λ₁=1.0
- std([r¹, r²]) ≈ 0.3–0.7 (reward_scale=0.1 적용 후 ≈ 0.03–0.07)
- advantage 크기 ≈ (r^i - mean) / 0.05 = ±1~5 수준 → 허용 범위

---

## 7. 하이퍼파라미터

| 파라미터 | 값 | 근거 |
|---------|-----|------|
| G (병렬 환경 수) | 10 | M²GRPO와 동일 |
| T (episode horizon) | 100 | M²GRPO와 동일 |
| γ (discount) | — | **NRPO는 미사용** (episode return 계산 불필요) |
| clip ε | 0.2 | 표준값 |
| lr | 1e-3 | 이전 Phase와 동일 |
| K (inner epochs) | 4 | M²GRPO와 동일 |
| reward_scale | 0.1 | Phase 2/3에서 확정 |
| entropy_coeff | 0.0 | Phase 2에서 확정 |
| advantage ε | 1e-8 | 표준값 |
| graph_type | `'full'` | 1차 구현 |
| n_episodes | 1000 | M²GRPO와 동일 (공정 비교) |

> **γ 미사용 주의**: NRPO는 episode-level return이 아닌 즉시 보상 $r^i_{j,t}$를 사용하므로 discount가 필요 없다. `collect_parallel_rollouts`에서 `gamma` 인자는 M²GRPO의 `returns` 계산에만 쓰이므로 그대로 유지.

---

## 8. 작업 순서

```
Day 1 (오전)  T4.1: make_neighbor_graph TDD + 구현
Day 1 (오후)  T4.2: compute_nrpo_advantages TDD + 구현 (Graph Laplacian 테스트 포함)
Day 2 (오전)  T4.3: parallel_envs.py rewards 키 추가 + 테스트
Day 2 (오후)  T4.4: NRPO.update() TDD + nrpo.py 구현
Day 3 (오전)  T4.5: train_nrpo.py smoke test + 구현
Day 3 (오후)  3 seeds × 1000 episodes 실험 실행
Day 4         MAPPO / M²GRPO / NRPO 비교표 작성
```

---

## 9. 주의사항

1. **γ 미사용**: NRPO advantage는 즉시 보상 $r^i_{j,t}$ 직접 사용 — discounted return 계산 없음.

2. **advantages shape 차이**:
   - M²GRPO: `[G, N]` → `unsqueeze(1).expand(G, T, N)`
   - NRPO: `[G, T, N]` → 직접 사용 (broadcast 없음)
   - `update()` 내부 flatten 시 두 알고리즘 모두 `[G*T*N]`으로 동일하게 처리됨

3. **axis 방향**:
   - `compute_nrpo_advantages`에서 이웃 axis = `-1` (에이전트 축)
   - `compute_magrpo_advantages`에서 환경 axis = `0`
   - 혼동 주의 — T4.2의 `test_nrpo_axis_different_from_magrpo` 테스트로 명시적 검증

4. **backward compatibility**: `parallel_envs.py`에 `"rewards"` 키 추가 시 M²GRPO 학습 코드(`train_m2grpo.py`)는 해당 키를 사용하지 않으므로 영향 없음.

5. **Graph Laplacian 단위 테스트**: `test_nrpo_numerator_equals_graph_laplacian`은 논문의 theoretical contribution을 코드로 검증하는 테스트. 반드시 통과 확인.

---

## 10. 다음 단계 (Phase 4 완료 후)

**Week 4**: N=3에서 3 알고리즘 × 3 seeds 비교 (env_steps 기준 학습 곡선)
- 기대: NRPO ≥ MAPPO > M²GRPO (sample efficiency 기준)
- 실패 시 Plan B: benchmark paper로 전환 (`docs/nrpo-research-proposal.md` §4)

**Week 5**: N=3,5,7 scalability + OOD generalization 본 실험
- N=3 학습 → N=5 zero-shot evaluation
- NRPO의 sparse graph 특성이 N 증가에서 유리한지 검증 (가설 H1)

**Week 6**: Ablation
1. 이웃 정의: `full` vs `role` vs `ring` (N=5 이상)
2. step-level vs episode-level (이미 M²GRPO로 부분 확인됨)
3. KL regularization 유무
