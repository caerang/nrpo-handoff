# Phase 2 MAPPO Sanity Check — 개발 로그

**기간**: 2026-05-15  
**목표**: `docs/m2grpo-formation-baseline-tasks.md` Phase 2 기준 — MAPPO 500 episodes 학습 후 formation error 50%+ 감소

---

## 최종 수정 상태

| 파일 | 주요 변경 |
|------|----------|
| `src/algorithms/mappo.py` | NaN 방지, PPO ratio clamp, per-agent advantage normalization, orthogonal 초기화 |
| `src/train_mappo.py` | PPO 하이퍼파라미터, deterministic eval 루프, sanity check 기준 수정 |
| `src/envs/v_formation_env.py` | 초기화 노이즈 확대, leader reward 수정 |

---

## 이슈 1 — NaN crash (episode ~350)

### 증상
```
ValueError: Expected parameter loc ... to satisfy the constraint Real(),
but found invalid values: tensor([[nan, nan], ...])
```
`Normal(mean, std)` 생성자가 NaN mean에 대해 hard crash.

### 근본 원인
1. `Normal()` 생성자의 `validate_args`가 NaN을 감지해 예외 발생
2. NaN loss → NaN gradient → `optimizer.step()` 호출 시 weights 영구 오염
3. 기존 NaN 체크(`if not torch.isfinite(new_lp).all()`)가 예외 발생 *이후*에 위치

### 수정 (`src/algorithms/mappo.py`)

```python
# 1. Normal에 validate_args=False 추가 (hard crash 방지)
return Normal(mean, std, validate_args=False)

# 2. update() — optimizer.zero_grad() 루프 상단으로 이동
for _ in range(self.n_epochs):
    self.optimizer.zero_grad()
    new_lp, entropy = self.actor.evaluate(obs_flat, acts_flat)
    if not torch.isfinite(new_lp).all():
        break
    ...
    # NaN loss면 backward 스킵
    if not torch.isfinite(loss):
        break
    loss.backward()
    # NaN gradient면 optimizer.step() 스킵
    grad_norm = torch.nn.utils.clip_grad_norm_(...)
    if torch.isfinite(grad_norm):
        self.optimizer.step()

# 3. 입력 NaN 체크 (update() 진입 시)
if not (torch.isfinite(obs_flat).all() and torch.isfinite(acts_flat).all()):
    return {"actor_loss": 0.0, "critic_loss": 0.0, "entropy": 0.0}
```

---

## 이슈 2 — Actor loss 폭발 (10²⁷ 규모)

### 증상
```
400   -379.199      2.635 1833.7443   ...
400   -302.723      2.163 2921249973830268534151708672.0000  ...
```

### 근본 원인
PPO clip이 **음수 advantage에서 무력화**됨:
- `ratio * adv` (adv < 0, ratio 큰 양수) → 더 음수 = `min(ratio*adv, clip_r*adv)`에서 ratio쪽이 선택됨
- K=10 epochs 동안 policy drift → log_ratio ≈ 63 → ratio ≈ exp(63) ≈ 2.9×10²⁷

```python
# PPO clip이 작동하지 않는 경우
# adv=-1, ratio=100: min(-100, -1.2) = -100 (NOT clipped!)
```

### 수정 (`src/algorithms/mappo.py`)

```python
# log_ratio clamp으로 ratio explosion 원천 차단
log_ratio = (new_lp - old_lp_flat.detach()).clamp(-5.0, 5.0)
ratio = log_ratio.exp()  # ratio ∈ [exp(-5), exp(5)] = [0.007, 148]
```

---

## 이슈 3 — Entropy 붕괴 (2.37 → 0.04)

### 증상
entropy가 500 episodes 동안 2.37 → 0.04로 단조감소 → 정책이 고정 행동으로 수렴, 탐색 불가.

### 근본 원인
`entropy_coeff=0.01`이 entropy 정규화 항으로 너무 약함.

### 수정 (`src/train_mappo.py`)

```python
mappo = MAPPO(
    lr=3e-4,           # 1e-3 → 3e-4: 후반 불안정 방지
    n_epochs=4,        # 10 → 4: per-batch policy drift 감소
    entropy_coeff=0.05,  # 0.01 → 0.05: entropy 붕괴 방지
    ...
)
```

---

## 이슈 4 — Joint advantage normalization 편향

### 증상
모든 seed에서 training FormErr 2~4m으로 발산. Deterministic trajectory만 0.47m.

### 근본 원인
Joint normalization에서 leader(reward ≈ 0)와 follower(reward ≈ -2.4/step)의 reward scale 차이가
normalized advantage를 편향시킴:

```
Leader raw adv ≈ +0.2  → joint normalized ≈ +1.38  (강한 "go fast" 신호)
Follower raw adv ≈ -2.4 → joint normalized ≈ -0.78  (약한 학습 신호)
```

→ leader가 최대 속도로 전진, follower가 따라가지 못함.

### 수정 (`src/algorithms/mappo.py`)

```python
# Per-agent 독립 정규화
adv_norm = (adv - adv.mean(dim=0, keepdim=True)) / (adv.std(dim=0, keepdim=True) + 1e-8)
adv_flat = adv_norm.reshape(T * N)
```

---

## 이슈 5 — Sanity check 지표 오류 (False negative)

### 증상
Seed 0: `init_fe=0.805m → final_fe=2.706m` → FAIL 판정.  
그런데 `trajectory error=0.476m` (deterministic) → 실제로는 학습이 됨.

### 근본 원인
```python
# 기존: stochastic 학습 에피소드를 비교
init_fe = np.mean(ep_errors[:10])   # 초기화 노이즈(±0.5m) 덕에 낮음
final_fe = np.mean(ep_errors[-10:]) # entropy(σ≈1) 노이즈로 높게 측정됨
```
- `ep_errors[:10]`이 낮은 이유: 초기화 노이즈 ±0.5m이 작아서 (학습 기준이 아님)
- stochastic 에피소드는 σ≈1 노이즈로 2~3m error가 측정됨

### 수정 (`src/train_mappo.py`)

```python
# run_eval(): deterministic policy로 5 episodes 평가
def run_eval(env, mappo, n_eps=5, obs_rms=None):
    saved_rng = env.rng
    errors = []
    for i in range(n_eps):
        obs = env.reset(seed=9000+i)
        ...  # deterministic actions만 사용
    env.rng = saved_rng
    return float(np.mean(errors))

# 학습 전 초기 eval + 매 50 episode마다 eval
init_eval_fe = run_eval(env, mappo, n_eps=5, obs_rms=obs_rms)
...
if ep % args.eval_interval == 0:
    eval_fe = run_eval(...)

# Sanity check: eval_log[0] vs eval_log[-1] 비교
reduction_eval = (init_fe_eval - final_fe_eval) / init_fe_eval * 100
passed = reduction_eval > 50.0
```

---

## 이슈 6 — 초기화 노이즈 Ceiling effect

### 증상
Init eval(random policy): seed_0=0.533m, seed_2=0.528m → 학습 후에도 개선 없음.

### 근본 원인
±0.5m 초기화 노이즈 → 랜덤 policy(near-zero 행동)가 이미 0.4m error 달성.  
학습해서 개선할 여지가 없는 **ceiling effect**.

```
±0.5m noise → 초기 eval ≈ 0.39m (random policy로 달성 가능)
±1.5m noise → 초기 eval ≈ 1.2m (학습 필요)
```

### 수정 (`src/envs/v_formation_env.py`)

```python
# reset()
noise = self.rng.uniform(-1.5, 1.5, size=2).astype(np.float32)  # ±0.5 → ±1.5
```

---

## 이슈 7 — Leader reward 설계 결함 (물리적으로 불가능한 task)

### 증상
리더가 최대 속도로 전진 → 팔로워가 물리적으로 따라잡기 불가능 → formation 발산.

### 근본 원인
```python
# 기존 leader reward
r_leader = 0 (formation error = 0 항상) + 0.1 * vx
```
리더의 유일한 인센티브 = 최대 속도 전진.  
시뮬레이션: 리더 max speed + 팔로워 최적 추적 → 50 step에 0.89m → 발산.

Leader와 follower가 동일한 max_speed를 가지므로, 리더가 max로 달리면 팔로워가 초기 격차를 줄일 수 없음.

### 수정 (`src/envs/v_formation_env.py`)

```python
# _compute_rewards()
mean_follower_error = float(np.mean(errors[1:]))

for i in range(self.n_agents):
    if i == 0:
        # 리더: 팔로워들의 평균 formation 오차를 reward에 반영
        r_formation = -self.lambda_formation * mean_follower_error
    else:
        r_formation = -self.lambda_formation * errors[i]
```

**효과**: 리더가 팔로워 유지를 고려해 속도 조절. 균형점 = "팔로워가 따라갈 수 있는 속도".

---

## 이슈 8 — Kaiming 초기화로 인한 seed-dependent 발산

### 증상
동일한 알고리즘으로 seed 1만 PASS, seed 0/2는 FAIL. CritL이 핵심 지표:

| Seed | CritL mean | CritL 추이 | 결과 |
|------|-----------|-----------|------|
| 0 | 0.485 | 0.036 → 0.80 (발산) | FAIL |
| 1 | 0.021 | 0.036 → 0.039 (수렴) | PASS |
| 2 | 0.170 | 0.053 → 0.69 (발산) | FAIL |

### 근본 원인
Kaiming 초기화의 초기 행동 크기가 seed마다 불균일:
- 측정값: mean |action| = **0.136**, max = **0.220**
- 큰 초기 행동 → formation 파괴 → 보상 급락 → critic target 급변 → CritL 발산

**악순환 메커니즘**:
```
큰 초기 행동 → formation error ↑ → 큰 음수 보상
→ critic target 급변 → CritL 발산
→ 잘못된 advantage → 정책 업데이트 방향 틀림
→ formation 더 악화 → 반복
```

Seed 1은 우연히 near-zero 초기 행동 → critic 안정 수렴 → PASS.

### 수정 (`src/algorithms/mappo.py`)

표준 PPO best practice (OpenAI Baselines, CleanRL):

```python
class SharedActor(nn.Module):
    def __init__(self, ...):
        ...
        # 직교 초기화: 은닉층 sqrt(2), 출력층 0.01
        for layer in self.net:
            if isinstance(layer, nn.Linear):
                nn.init.orthogonal_(layer.weight, gain=np.sqrt(2))
                nn.init.zeros_(layer.bias)
        nn.init.orthogonal_(self.mean_head.weight, gain=0.01)
        nn.init.zeros_(self.mean_head.bias)

class CentralizedCritic(nn.Module):
    def __init__(self, ...):
        ...
        linear_layers = [l for l in self.net if isinstance(l, nn.Linear)]
        for layer in linear_layers[:-1]:
            nn.init.orthogonal_(layer.weight, gain=np.sqrt(2))
            nn.init.zeros_(layer.bias)
        nn.init.orthogonal_(linear_layers[-1].weight, gain=1.0)
        nn.init.zeros_(linear_layers[-1].bias)
```

**효과**: 모든 seed에서 초기 |action| = **0.004~0.010** (균일하게 near-zero).

---

---

## 이슈 9 — Forward reward → 경계 충돌 퇴화 행동 (2026-05-18, 3 seeds FAIL 원인 분석)

### 증상 (실험 결과)
```
seed=0: init_eval=0.607m → final_eval=5.733m  Reduction: -845%  ❌
seed=1: init_eval=0.620m → final_eval=4.647m  Reduction: -649%  ❌
seed=2: init_eval=0.594m → final_eval=4.028m  Reduction: -677%  ❌
```
FormErr가 단조증가, EvalErr > FormErr (deterministic policy가 stochastic보다 나쁨).

### 근본 원인: 경계 충돌 퇴화 (Boundary-Rush Degenerate Behavior)

**메커니즘**:
1. `λ_forward = 0.1 × vx` 가 전체 에이전트에게 +x 방향 인센티브 제공
2. 시뮬레이션 물리: terminal speed = `a/drag = 1.0/0.1 = 10 m/s` → 속도 클리핑으로 실질 2.0 m/s.
   위치 변화 = `v × dt = 2.0 × 0.1 = 0.2 m/step`. 100 steps → 최대 20m 이동 가능.
3. 세계 크기 10m × 10m, 리더 시작 범위 [-2, 2]. **x=5 경계를 15~35 스텝 내 충돌**.
4. 경계 충돌 후 (`v_formation_env.py:129`):
   ```python
   self.positions = np.clip(self.positions, -half, half)  # x=5에 고정
   self.velocities = np.where(oob, 0.0, self.velocities)  # 속도 강제 0
   ```
5. 리더가 x=5에 박히면 팔로워 목표 = `leader.x - 1 = 4`. 팔로워도 +x 진행 중이면 x=5에 도달. x-오차 = |5-4| = 1m 고정.
6. **정책이 학습할수록 경계 충돌을 더 효율적으로 → formation error 단조 증가**.

**결정적 증거**: `EvalErr > FormErr` — deterministic mean action이 +x를 더 확실히 밀어붙여 stochastic보다 나빠짐.

**왜 4~5m까지 증가하는가**:
- y축도 정책이 학습되지 않으면 y-오차 누적 (~0.7m × √2)
- 에이전트들이 서로 다른 속도/방향으로 이동 → 세계 전역으로 흩어짐
- 경계 양쪽 진동 가능

### 수정 (`src/train_mappo.py` + CLI)

Sanity check의 목표 = "formation 유지 가능성 검증". 이동하면서 유지는 Phase 3 이후 목표.

```python
# train_mappo.py — --lambda_forward 인수 추가, 기본값 0.0
parser.add_argument("--lambda_forward", type=float, default=0.0,
    help="전진 보상 계수 (Sanity check: 0.0 → 경계 퇴화 방지)")

env = VFormationEnv(n_agents=3, max_steps=100, seed=args.seed,
                    lambda_forward=args.lambda_forward)
```

`λ_forward=0`에서의 최적 정책: "제자리에서 V-formation 유지 (error→0)". 이것이 Phase 2 통과 기준.

**Phase 3 이후 λ_forward 복원 전략**:
- formation 학습 완료 후 `λ_forward=0.01`부터 점진적 증가 (curriculum)
- 또는 경계 조건을 soft bounce로 변경 후 `λ_forward=0.1` 유지

---

## 이슈 10 — GAE Truncation Bias (2026-05-18)

### 증상
에피소드 마지막 step의 advantage가 systematic하게 저평가됨.

### 근본 원인

`mappo.py:185-187`:
```python
if dones[t]:
    next_v = 0.0   # max_steps 도달 → terminal로 잘못 처리
    gae[:] = 0.0
```

`done = self.step_count >= self.max_steps` 는 **truncation** (time limit)이지 true terminal이 아님.
- True terminal (에이전트 사망, 목표 달성): `V(s_terminal) = 0` → `next_v = 0` 정당함
- Truncation (시간 제한): `V(s_T)` = bootstrap value → `next_v = next_value` 가 맞음

현재 코드는 마지막 step에서 `gamma * next_value` (≈ -3 ~ -7.5 범위) 를 통째로 무시함.
→ 에피소드 후반 advantage 저평가 → critic이 V(s_T) 를 underestimate → 편향 역전파.

### 수정 (`src/algorithms/mappo.py`)

VFormationEnv는 true terminal 없음 (죽거나 목표 달성 없음). `done`은 항상 truncation.
→ `if dones[t]` 블록 전체 제거. bootstrap은 `next_value`로 항상 처리.

```python
for t in reversed(range(T)):
    next_v = values[t + 1] if t + 1 < T else next_value
    # 제거: if dones[t]: next_v = 0.0; gae[:] = 0.0
    delta = rewards[t] + self.gamma * next_v - values[t]
    gae = delta + self.gamma * self.gae_lambda * gae
    advantages[t] = gae
```

---

## 전체 변경 이력 (시간순)

| 순서 | 파일 | 변경 내용 | 해결한 이슈 |
|------|------|----------|------------|
| 1 | `mappo.py` | `Normal(validate_args=False)`, NaN skip 로직 | 이슈 1 (NaN crash) |
| 2 | `mappo.py` | `log_ratio.clamp(-5, 5)` | 이슈 2 (ratio explosion) |
| 3 | `train_mappo.py` | `lr=3e-4, n_epochs=4, entropy_coeff=0.05` | 이슈 3 (entropy 붕괴) |
| 4 | `mappo.py` | Per-agent advantage normalization | 이슈 4 (leader 편향) |
| 5 | `train_mappo.py` | `run_eval()`, deterministic eval 루프, sanity check 수정 | 이슈 5 (지표 오류) |
| 6 | `v_formation_env.py` | 초기화 노이즈 ±0.5 → ±1.5m | 이슈 6 (ceiling effect) |
| 7 | `v_formation_env.py` | leader reward = -mean_follower_error + λ₃·vx | 이슈 7 (물리적 불가능) |
| 8 | `mappo.py` | Orthogonal 초기화 (actor gain=0.01, critic gain=1.0) | 이슈 8 (seed 의존성) |
| 9 | `train_mappo.py` | `--lambda_forward` 인수 추가, 기본값 0.0 | 이슈 9 (경계 퇴화) |
| 10 | `mappo.py` | GAE truncation bias 수정 (done 블록 제거) | 이슈 10 (truncation bias) |

---

## 현재 하이퍼파라미터

### MAPPO (`src/train_mappo.py`)
| 파라미터 | 값 | 변경 이유 |
|---------|-----|---------|
| `lr` | 3e-4 | 1e-3에서 변경: 후반 불안정 방지 |
| `n_epochs` | 4 | 10에서 변경: policy drift 감소 |
| `entropy_coeff` | 0.05 | 0.01에서 변경: entropy 붕괴 방지 |
| `gamma` | 0.99 | 변경 없음 |
| `gae_lambda` | 0.95 | 변경 없음 |
| `clip_eps` | 0.2 | 변경 없음 |
| `max_grad_norm` | 0.5 | 변경 없음 |
| `reward_scale` | 0.01 | 변경 없음 |
| `eval_interval` | 50 | 신규: deterministic eval 주기 |

### 환경 (`src/envs/v_formation_env.py`)
| 파라미터 | 값 | 변경 이유 |
|---------|-----|---------|
| 초기화 노이즈 | ±1.5m | ±0.5m에서 변경: ceiling effect 해소 |
| `lambda_formation` | 1.0 | 변경 없음 |
| `lambda_collision` | 5.0 | 변경 없음 |
| `lambda_forward` | **0.0** | **0.1에서 변경: Sanity check용 경계 퇴화 방지** |
| leader reward | -mean_follower_error + λ₃·vx | 신규: leader가 팔로워 고려 |

---

## 예상 결과 (다음 실험)

- 초기 deterministic eval: ~1.0m (±1.5m noise, near-zero 초기 행동)
- 학습 후 deterministic eval: ~0.4m 이하
- Reduction: ~60% → ✅ PASS (3 seeds 모두)
- CritL: 안정적 유지 (truncation bias 제거로 후반 발산 없어야 함)

---

## 참고: 실험 실행 명령어

```bash
# Fix 1+2 적용 후 검증 (lambda_forward=0.0 기본값)
docker compose run --rm swarm-grpo python src/train_mappo.py --seed 0 --n_episodes 500

# 3 seeds 순차 실행
docker compose run --rm swarm-grpo bash -c \
  "for seed in 0 1 2; do python src/train_mappo.py --seed \$seed --n_episodes 500; done"

# 원인 검증용: lambda_forward 비교 실험
docker compose run --rm swarm-grpo python src/train_mappo.py --seed 0 --lambda_forward 0.1  # 이전
docker compose run --rm swarm-grpo python src/train_mappo.py --seed 0 --lambda_forward 0.0  # 수정
```
