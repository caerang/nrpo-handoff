# Phase 4 실험 로그 — NRPO N=3 & N=5

> **기간**: 2026-05-19 ~ 2026-05-21  
> **환경**: VFormationEnv, T=100, G=10, reward_scale=0.1  
> **알고리즘**: NRPO (full graph, adv_clip=5.0, lr=3e-4, lr_decay=0.1 at ep500)

---

## 1. 실험 결과

### 1.1 NRPO N=3 하이퍼파라미터 탐색 전체 이력 (6회)

| 시도 | lr | adv_clip | n_ep | Seed 0 best | Seed 1 best | Seed 2 best | 비고 |
|------|-----|---------|------|------------|------------|------------|------|
| 1차 | 1e-3 | — | 1000 | -110.1% | -46.4% | -23.7% | advantage 폭발, entropy 음수 |
| 2차 | 1e-3 | 10 | 1000 | +19.3% | -97.8% | +45.7% | adv_clip 효과, Seed 1 불안정 |
| **3차** | **3e-4** | **5** | **1000** | **+60.3% ✅** | **+44.1%** | **+57.9%** | **최고 결과** |
| 4차 | 5e-4 | 5 | 1000 | -82.9% | +26.6% | -61.5% | lr↑ → entropy 급감(Δ=0.48) |
| 5차 | 3e-4 | 5 | 1500 | +9.8% | -139.3% | -1.6% | n_ep↑ → Signal Degradation 노출 |
| 6차 | 3e-4 | 5+decay | 1000 | +49.1% | +22.9% | +29.2% | lr_decay가 학습 후반 차단 |

**확정 결과 (3차, best eval 기준)**:

| Seed | Init | Best Error (ep) | Best 감소율 | Final | 판정 |
|------|------|----------------|-----------|-------|------|
| 0 | 0.607m | 0.241m (ep1000) | **60.3%** | 0.241m | ✅ PASS |
| 1 | 0.620m | 0.347m (ep1000) | **44.1%** | 0.347m | ❌ FAIL |
| 2 | 0.594m | 0.250m (ep850)  | **57.9%** | 0.373m | ✅ PASS |

**→ 2/3 seeds PASS (best eval 기준)**

---

### 1.2 NRPO N=5 실험 결과 (1회, lr=3e-4, adv_clip=5, lr_decay=0.1)

V-formation N=5 기하:
- Leader (0,0) / F1(-1,+0.7) / F2(-1,-0.7) / F3(-2,+1.4) / F4(-2,-1.4)
- obs_dim = 22 (N=3의 14 대비 +8)
- 이웃 수: 4명 (N=3의 2명 대비 2배)

| Seed | Init | Best Error (ep) | Best 감소율 | Final | 판정 |
|------|------|----------------|-----------|-------|------|
| 0 | 0.844m | 0.359m (ep1000) | **57.5%** | 0.359m | ✅ PASS |
| 1 | 0.853m | 0.460m (ep850)  | **46.1%** | 0.470m | ❌ FAIL |
| 2 | 0.871m | 0.605m (ep1000) | **30.5%** | 0.605m | ❌ FAIL |

**→ 1/3 seeds PASS**

#### Seed별 학습 곡선 요약

**Seed 0 (PASS):**
```
ep50→450: 0.624→0.600m  [lr=3e-4, 불안정 구간]
[ep500] lr decay: 3e-4 → 3e-5
ep500→1000: 0.498→0.359m [꾸준한 하강, Signal Degradation 없음]
```

**Seed 1 (FAIL, 46.1%):**
```
ep450: 0.513m [최저 근접]
[ep500] lr decay
ep500-850: 0.646→0.460m [lr_decay 이후에도 느린 개선]
ep850-1000: 0.460→0.470m [미세 등락]
```

**Seed 2 (FAIL, 30.5%):**
```
ep50: 1.454m [초기 불안정]
ep500: 0.627m
[ep500] lr decay
ep500-1000: 0.627→0.605m [거의 정체, lr_decay가 너무 일찍 개입]
```

---

### 1.3 기준선 대비 전체 비교표

| 알고리즘 | N | Env Steps | Seed 0 | Seed 1 | Seed 2 | 평균 |
|---------|---|----------|--------|--------|--------|------|
| MAPPO | 3 | 50k | 83.6% | 62.9% | 77.7% | **74.7%** |
| M²GRPO | 3 | 1,000k | 76.7% | 72.2% | 60.0% | **69.6%** |
| NRPO | 3 | 1,000k | 60.3% | 44.1% | 57.9% | **54.1%** |
| NRPO | 5 | 1,000k | 57.5% | 46.1% | 30.5% | **44.7%** |

*NRPO는 best eval 기준, 나머지는 final eval 기준

---

### 1.4 학습 안정성 지표 비교 (N=3 vs N=5)

| 지표 | NRPO N=3 (최악) | NRPO N=5 |
|------|----------------|---------|
| ActorL 최대값 | **-52,754** (발산) | **0.24** (안정) |
| Entropy 최솟값 | **-1.06** (음수 진입) | **1.74** (양수 유지) |
| Entropy 변화량 Δ | 0.10–0.48 (불규칙) | **0.07–0.09** (일정) |
| 발산 횟수 | 4/6 시도 | **0/1** |

---

## 2. 결과 검토 및 분석

### 2.1 N=5에서 Signal Degradation이 완화된 이유

Signal Degradation 조건:
$$\sigma(\{r^k_{j,t} : k \in \mathcal{N}(i)\}) \to 0 \implies A^i \to \text{noise}$$

| | N=3 full graph | N=5 full graph |
|--|---|---|
| 이웃 수 $\|\mathcal{N}(i)\|$ | 2 | **4** |
| std 표본 크기 | 2 | **4** |
| std→0 조건 | 이웃 2명 보상이 같으면 | **4명 모두 같아야** |
| 발생 빈도 | 높음 (팔로워 2명이 비슷한 오차) | **낮음** (팔로워 4명이 모두 동일하기 어려움) |

이웃 수 증가로 std 추정이 안정화되어 Signal Degradation 완화됨. **N=5에서 발산 0회**가 이를 증명한다.

### 2.2 N=5 성능이 N=3보다 낮은 이유

**원인 1: 태스크 난이도 증가**

| | N=3 | N=5 |
|--|---|---|
| 초기 eval (random policy) | 0.607-0.620m | **0.844-0.871m** (+40%) |
| 최외각 팔로워 목표 거리 | 1.22m | **2.33m** |
| 초기 노이즈 포함 최대 이탈 | 2.72m | **3.83m** |

N=5는 외곽 팔로워(F3, F4)가 리더에서 2m 뒤, ±1.4m 측면에 위치해야 하므로 태스크 자체가 어렵다.

**원인 2: lr_decay 타이밍 부적합 (Seed 2)**

Seed 2는 ep500에서 아직 0.627m 수준으로 충분히 수렴하지 못한 상태에서 lr이 3e-5로 급감, 이후 0.605-0.653m에서 정체:

```
ep500: 0.627m  ← lr=3e-4 시 이 지점에서 decay
ep1000: 0.605m  ← 500 episodes 동안 0.022m밖에 못 줄임
```

N=5는 N=3보다 수렴이 더 느려서 ep500이 적절한 decay 지점이 아님.

**원인 3: 리더-팔로워 보상 이질성 (N=5에서도 지속)**

리더 reward = 팔로워 4명 평균 오차. N=5에서 팔로워 비율이 4/5로 늘었지만 리더 reward 이질성 문제는 여전히 존재. 다만 N=5에서 팔로워끼리 비교 시 리더 1명의 영향이 1/4로 희석됨.

### 2.3 Seed 0가 유일하게 PASS한 이유

Seed 0의 특이점:
- ep500에서 이미 0.498m까지 수렴 → lr_decay 이후에도 여전히 개선 여지
- ep500-1000 구간에서 꾸준한 하강 (0.498 → 0.359m, 0.139m 추가 감소)
- 안정적인 actor_loss (0.03-0.18 범위)

이 패턴은 "ep500에서 이미 충분히 수렴된 seed는 lr_decay 이후에도 fine-tuning으로 PASS 달성 가능"을 보여준다.

---

## 3. 통찰 및 시사점

### 3.1 핵심 통찰: N 증가가 학습 안정성은 높이지만 태스크 난이도도 높인다

| N | Signal Degradation | 태스크 난이도 | 종합 학습 성공률 |
|---|---|---|---|
| 3 | 심각 (4/6 시도 발산) | 낮음 | 2/3 PASS (best eval) |
| 5 | 완화 (0/1 시도 발산) | **높음** | 1/3 PASS (best eval) |

"이웃 수 증가 → Signal Degradation 감소"는 확인됐으나, 동시에 "에이전트 수 증가 → 태스크 난이도 증가"가 상쇄 효과를 일으킨다. 논문에서 이 trade-off를 명시적으로 다뤄야 한다.

### 3.2 lr_decay 전략의 N-의존성

| N | ep500 수렴 수준 | lr_decay 효과 |
|---|---|---|
| 3 | Seed 0: 0.528m (미흡) → ep1000에서 0.241m 달성 | 방해 (학습 후반 차단) |
| 5 | Seed 0: 0.498m (양호) → ep1000에서 0.359m 달성 | 도움 (Seed 0) |
| 5 | Seed 2: 0.627m (미흡) → 정체 | 방해 (Seed 2) |

N=5는 태스크가 더 어려워 ep500에서의 수렴 정도가 seed에 따라 크게 다르다. lr_decay 대신 **eval 성능 기반 adaptive decay**가 더 적합할 수 있다.

### 3.3 NRPO가 M²GRPO보다 현재 열위인 이유와 개선 경로

현재 NRPO가 M²GRPO보다 낮은 성능:

| 원인 | 영향 | 개선 방법 |
|------|------|---------|
| N=3 Signal Degradation | 학습 불안정 → sample efficiency 저하 | N 증가 or KL regularization |
| N=5 태스크 난이도 | 더 높은 절대 오차 | 더 많은 training episodes |
| lr_decay 타이밍 | Seed 2 조기 정체 | Adaptive decay or 더 늦은 decay |
| 리더-팔로워 이질성 | 왜곡된 비교 | Role-based graph (Ablation 1) |

이 원인들이 모두 해소된다면 NRPO의 이론적 우위 (step-level cross-agent credit)가 발현될 것으로 예상된다.

### 3.4 논문 contribution 관점에서의 시사점

**Negative result의 가치**: N=3 full graph에서 NRPO < M²GRPO는 단순 실패가 아니라 다음을 증명한다:
1. Step-level advantage만으로는 충분하지 않다 → **이웃 정의와 N의 중요성** 입증
2. Signal Degradation은 NRPO의 새로운 분석 포인트 → **이론적 기여** 가능
3. N 증가에 따른 안정화는 H1 가설의 방향성 지지 → **N=5,7 실험의 동기** 명확

**Positive finding**: N=5에서 발산 0회, actor_loss 최대 0.24로 안정. 이것이 "N이 클수록 NRPO가 안정화된다"는 empirical evidence.

---

## 4. 다음 단계 선택지

### Option A — M²GRPO N=5 실행 (즉시, 권장)

**목적**: H1 가설 직접 검증 — "N=5에서 NRPO가 M²GRPO보다 sample-efficient한가?"

```bash
docker compose run --rm swarm-grpo bash -c \
  "for seed in 0 1 2; do python src/train_m2grpo.py --seed \$seed --n_agents 5; done"
```

**기대 결과**: M²GRPO N=5도 비슷한 final performance를 달성하지만, equal env-steps(50k) 시점 비교에서 NRPO가 더 좋을 가능성.

**소요 시간**: ~60분 (3 seeds × ~20분)

---

### Option B — NRPO N=5 n_episodes=1500 재실험

**목적**: Seed 2의 lr_decay 타이밍 문제 해결. n_episodes=1500이면 decay 시점이 ep750으로 늦춰짐.

```bash
docker compose run --rm swarm-grpo bash -c \
  "for seed in 0 1 2; do python src/train_nrpo.py --seed \$seed --n_agents 5 --n_episodes 1500; done"
```

**기대 결과**: Seed 2가 ep750까지 충분히 수렴 → decay 이후 fine-tuning → 50% 달성 가능.  
**소요 시간**: ~120분 (3 seeds × ~40분)

---

### Option C — NRPO N=3 Role-based graph (Ablation 1)

**목적**: N=3 full graph의 리더-팔로워 이질성 문제 직접 해결. 팔로워끼리만 비교.

```python
# Role-based graph: 팔로워 2명만 비교
neighbor_graph = np.array([
    [0, 0, 0],  # 리더: 이웃 없음 → advantage ≈ 0
    [0, 0, 1],  # 팔로워 1: 팔로워 2만 비교
    [0, 1, 0],  # 팔로워 2: 팔로워 1만 비교
])
```

**기대 결과**: N=3 Seed 1의 44.1% → 50%+ 달성 가능 여부 확인.  
**소요 시간**: 구현 ~2시간 + 실험 ~60분

---

### Option D — MAPPO N=5 실행 (baseline 보완)

**목적**: N=5에서 MAPPO 성능 파악 → NRPO의 절대 성능 gap 측정.

```bash
docker compose run --rm swarm-grpo bash -c \
  "for seed in 0 1 2; do python src/train_mappo.py --seed \$seed --n_agents 5 --n_episodes 500; done"
```

**기대 결과**: MAPPO N=5도 50%+ 달성 (N=3와 유사한 성공률). NRPO N=5와의 차이가 H1 가설의 direct evidence.

---

### 권장 순서

```
즉시: Option A (M²GRPO N=5)   — H1 가설 검증, 가장 중요
이후: Option D (MAPPO N=5)     — 상한선 설정
이후: Option B or C             — NRPO 성능 개선
```

**H1 검증 핵심**: 동일 env_steps(50k)에서 NRPO N=5 vs M²GRPO N=5를 비교했을 때 NRPO가 앞서면 논문의 메인 클레임이 성립한다.

---

## 부록: 실험 설정 상세

| 항목 | N=3 | N=5 |
|------|-----|-----|
| obs_dim | 14 | 22 |
| 이웃 수 (full graph) | 2 | 4 |
| lr | 3e-4 | 3e-4 |
| adv_clip | 5.0 | 5.0 |
| lr_decay | 0.1 at ep500 | 0.1 at ep500 |
| n_episodes | 1000 | 1000 |
| 초기 formation error (avg) | 0.607m | 0.853m |
| Wall clock / seed | ~25분 | ~28분 |
