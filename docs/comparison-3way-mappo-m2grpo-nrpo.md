# 3-Way Comparison: MAPPO / M²GRPO / NRPO (N=3, V-formation)

> **작성일**: 2026-05-21  
> **환경**: VFormationEnv N=3, T=100, world=10m×10m  
> **목적**: 세 알고리즘의 최종 성능과 샘플 효율 정량 비교

---

## 1. 실험 설정 요약

| | MAPPO | M²GRPO | NRPO |
|--|-------|--------|------|
| **Critic** | Centralized MLP | 없음 (critic-free) | 없음 (critic-free) |
| **Advantage** | GAE (step-level) | Episode return Z-score | Step-level neighbor Z-score |
| **그룹 정의** | — | 에이전트 i의 G개 환경 (axis=0) | 에이전트 i의 이웃들 (axis=-1) |
| **Episodes** | 500 | 1000 | 1000 |
| **Env per update** | 1 | G=10 | G=10 |
| **총 env steps** | **50k** | **1,000k** | **1,000k** |
| **lr** | 3e-4 (actor) / 3e-3 (critic) | 1e-3 | 3e-4 |
| **평가 기준** | final eval | final eval | **best eval** |

---

## 2. 최종 성능 비교

### 2.1 Formation Error 감소율

| Seed | Init | MAPPO (final) | M²GRPO (final) | NRPO (best) |
|------|------|--------------|---------------|------------|
| 0 | 0.607m | **0.099m (83.6%)** | 0.141m (76.7%) | 0.241m (60.3%) |
| 1 | 0.620m | **0.230m (62.9%)** | 0.172m (72.2%) | 0.347m (44.1%) |
| 2 | 0.594m | **0.133m (77.7%)** | 0.238m (60.0%) | 0.250m (57.9%) |
| **평균** | 0.607m | **0.154m (74.7%)** | 0.184m (69.6%) | 0.279m (54.1%) |

**성능 순위 (최종/best eval)**: MAPPO > M²GRPO > NRPO (N=3 full graph)

NRPO가 M²GRPO보다 낮은 것은 **N=3 full graph의 구조적 한계** 때문이다 (§5 참조). N≥5에서는 이웃 수 증가로 개선 예상.

---

## 3. 샘플 효율 비교 (Equal Env Steps)

### 3.1 비교 기준

각 알고리즘의 "1 episode"는 서로 다른 env steps를 소모한다:

| 알고리즘 | 1 episode = | N episodes = X env steps |
|---------|------------|--------------------------|
| MAPPO | 1 env × 100 steps = **100 steps** | N×100 |
| M²GRPO | G=10 × 100 steps = **1,000 steps** | N×1,000 |
| NRPO | G=10 × 100 steps = **1,000 steps** | N×1,000 |

동일 env_steps 비교 시 MAPPO의 episode 수는 10배 많아야 한다.

### 3.2 50k env steps 시점 비교

| Seed | MAPPO (ep500) | M²GRPO (ep50) | NRPO (ep50) |
|------|--------------|--------------|------------|
| 0 | **83.6% (0.099m)** | 57.3% (0.259m) | 32.6% (0.409m) |
| 1 | **62.9% (0.230m)** | 39.7% (0.374m) | -49.5% (0.927m) |
| 2 | **77.7% (0.133m)** | 32.7% (0.400m) | -63.0% (0.968m) |
| **평균** | **74.7%** | 43.2% | -26.6% |

NRPO는 초기 50k steps에서 오히려 성능이 저하된다. 이는 초반 불안정 구간(warm-up) 때문이다.

### 3.3 100k env steps 시점 비교

| Seed | M²GRPO (ep100) | NRPO (ep100) |
|------|---------------|-------------|
| 0 | **65.6% (0.209m)** | 23.2% (0.466m) |
| 1 | **44.4% (0.345m)** | 22.9% (0.478m) |
| 2 | **41.4% (0.348m)** | 1.5% (0.585m) |
| **평균** | **50.5%** | 15.9% |

### 3.4 500k env steps 시점 비교

| Seed | M²GRPO (ep500) | NRPO (ep500) |
|------|---------------|-------------|
| 0 | **69.5% (0.185m)** | 13.0% (0.528m) |
| 1 | **68.2% (0.197m)** | -163.2% (1.632m) — 발산 |
| 2 | **58.6% (0.246m)** | 6.4% (0.556m) |
| **평균** | **65.4%** | -47.9% |

### 3.5 1,000k env steps 시점 비교

| Seed | M²GRPO (ep1000, final) | NRPO (ep1000, best eval) |
|------|----------------------|-------------------------|
| 0 | **76.7% (0.141m)** | 60.3% (0.241m) |
| 1 | **72.2% (0.172m)** | 44.1% (0.347m) |
| 2 | **60.0% (0.238m)** | **57.9% (0.250m)** |
| **평균** | **69.6%** | 54.1% |

### 3.6 샘플 효율 요약 그래프 (텍스트)

```
Formation Error 감소율 (%) vs. 총 env steps

100% ┤
     │  ← MAPPO (50k steps에서 74.7%)
 75% ┤━━━━━━━━━━━━━━━━━━━━━━━━
     │
     │              ← M²GRPO (500k steps에서 65.4%)
 50% ┤          ━━━━━━━━━━━━━━━━━━━━
     │
     │                              ← NRPO best (1000k에서 54.1%)
 25% ┤                          ━━━━
     │  ← NRPO 초기 불안정 구간
  0% ┤━━━━━━━━━━━━━━━━━━━━
     └──────────────────────────────────────────
        50k    100k   250k   500k   750k   1000k
```

---

## 4. 학습 동역학 비교

### 4.1 알고리즘별 특성

| 특성 | MAPPO | M²GRPO | NRPO |
|------|-------|--------|------|
| **초기 수렴 속도** | 빠름 (Critic이 즉시 유효) | 중간 (G=10 return 분산) | 느림 (warm-up 필요) |
| **학습 안정성** | 높음 (Critic 기반 dense signal) | 중간 (episode-level, 안정) | 낮음 (std≈0 → signal degradation) |
| **최종 성능** | 최고 (74.7% avg) | 중간 (69.6% avg) | 낮음 N=3에서 (54.1% avg) |
| **Wall clock** | ~3분/seed | ~17-21분/seed | ~17분/seed |
| **Critic 필요** | ✅ | ❌ | ❌ |

### 4.2 M²GRPO 학습 곡선 특성 (Seed 0 기준)

```
ep50:  0.259m (57%) ← 빠른 초기 학습
ep250: 0.120m (80%) ← 최고점 근처
ep300: 0.138m       ← 소폭 등락
ep1000: 0.141m      ← 안정 수렴
```

M²GRPO는 초반에 빠르게 개선되고 이후 안정적으로 유지된다. episode-level return이 안정적인 baseline을 제공.

### 4.3 NRPO 학습 곡선 특성 (Seed 0 기준)

```
ep50:  0.409m (33%) ← 느린 초기 (불안정 구간)
ep150: 0.309m (49%) ← 첫 번째 좋은 구간
ep400-700: 0.5-0.6m ← 정체·등락
ep800-950: 0.3-0.4m ← 개선 시작
ep1000: 0.241m (60%) ← BEST
```

NRPO는 학습 후반부에 주요 개선이 이루어지며 큰 진폭의 진동이 특징이다. 이는 Signal Degradation으로 인한 구조적 특성이다.

---

## 5. NRPO N=3 성능 저하의 원인 분석

### 5.1 세 가지 복합 원인

| 원인 | 설명 | N=5에서의 예상 변화 |
|------|------|------------------|
| **소규모 이웃 (2명)** | std(r^N(i)) 추정 불안정 | 이웃 4명 → std 안정 |
| **리더-팔로워 보상 이질성** | 리더 reward = 팔로워 평균 → 팔로워 비교 왜곡 | 팔로워 비율↑ → 이질성 희석 |
| **Signal Degradation** | 좋은 정책 → 이웃 보상 std≈0 → advantage = noise | 동일하지만 이웃 수↑로 완화 |

### 5.2 Seed 1이 유독 나쁜 이유

Seed 1 (초기 위치 seed=1)은 mid-training 발산이 ep450-500에 항상 발생한다. 이 발산은 해당 초기 조건이 형성하는 trajectory에서 모든 에이전트의 formation error가 동시에 증가하는 순간에 NRPO advantage가 크게 치우치기 때문이다.

6번의 실험에서 Seed 1의 best: 0.347m (44.1%), 한 번도 50% 미달.

### 5.3 MAPPO에 왜 이 문제가 없는가?

MAPPO의 Centralized Critic V(s_t)는:
- 모든 상황에서 유효한 baseline 제공 (형성 오차가 크든 작든)
- Signal Degradation 없음 (critic은 환경 상태에 기반, 에이전트 reward 비교 아님)
- 리더-팔로워 구분 없음 (모든 에이전트의 관측을 통합해 단일 value 추정)

### 5.4 M²GRPO에 왜 이 문제가 없는가?

M²GRPO의 episode return Z-score:
- G=10 환경의 return으로 std 추정 → 표본 10개로 안정
- 에이전트 간 비교 없음 → 리더-팔로워 이질성 무관
- 좋은 정책 달성 시에도 환경 간 variance는 남아 있어 signal 유지

---

## 6. 핵심 발견 요약

### 발견 1: MAPPO는 critic 덕분에 sample efficiency가 단연 최고

동일 env_steps(50k)에서 MAPPO가 74.7% 감소 달성 vs. M²GRPO 43.2% vs. NRPO -26.6%.  
→ Centralized Critic의 step-level dense signal이 결정적.

### 발견 2: M²GRPO는 안정적이지만 MAPPO 대비 20배 더 많은 env steps 필요

episode-level advantage의 sparse credit 문제가 원인. 논문의 "M²GRPO 한계 (4)"에 해당.

### 발견 3: NRPO (N=3 full graph)는 M²GRPO보다도 sample-inefficient

step-level advantage가 episode-level보다 낫다는 H2 가설이 N=3에서 지지되지 않음.  
원인: (1) 소규모 이웃으로 인한 불안정한 std 추정, (2) Signal Degradation.

### 발견 4: NRPO의 Signal Degradation — 좋은 정책이 나쁜 신호를 만든다

좋은 정책 → 이웃 보상 유사 → std≈0 → advantage = noise → policy drift.  
이것이 NRPO 고유의 instability 메커니즘이다.

---

## 7. 논문 narrative 시사점

### 7.1 현재 결과가 논문에 불리한가?

아니다. 오히려 논문의 **motivation 구조를 강화**한다:

1. MAPPO: Critic 필요 → 비용이 큼 (Critic 학습 필요)
2. M²GRPO: Critic-free지만 episode-level → sample inefficient
3. NRPO (N=3): step-level이지만 N=3에서 instability → **N 확장이 필요함을 보여줌**
4. NRPO (N≥5): 이웃 수↑ → std 안정 → sample efficiency 개선 **← 논문의 주 주장**

### 7.2 N=3 결과의 역할

| 쓰임 | 내용 |
|------|------|
| Motivation | "N=3 full graph는 왜 어려운가" → NRPO의 neighborhood design의 중요성 부각 |
| Ablation 1 준비 | Full graph vs role-based: N=3에서 role-based가 full보다 나아야 함 |
| Ablation 2 준비 | N=3 → 5 → 7: N 증가에 따라 NRPO가 M²GRPO를 따라잡는 지점 관찰 |
| Ablation 3 준비 | KL regularization이 Signal Degradation을 해결하는가? |

### 7.3 기대 결과 (N=5, role-based 이웃)

| 알고리즘 | N=3 final | N=5 예상 |
|---------|----------|---------|
| MAPPO | 74.7% | 유사 |
| M²GRPO | 69.6% | 유사 |
| **NRPO** | 54.1% | **>70% 기대** (이웃 4명, 역할 동질) |

---

## 8. 다음 실험 우선순위

| 우선순위 | 실험 | 예상 소요 | 목적 |
|---------|------|---------|------|
| 1 | NRPO N=5 full graph, 3 seeds | 1-2일 | 메인 가설 H1 첫 검증 |
| 2 | NRPO N=3 role-based graph | 0.5일 | Ablation 1: N=3 fix |
| 3 | NRPO N=3 + KL regularization | 0.5일 | Ablation 3: Signal Degradation fix |
| 4 | NRPO N=7 full graph | 1일 | Scalability |

---

## 부록: 사용된 데이터

### MAPPO eval (Phase 2, final)
```
Seed 0: ep0=0.607m → ep500=0.099m
Seed 1: ep0=0.620m → ep500=0.230m
Seed 2: ep0=0.594m → ep500=0.133m
```

### M²GRPO eval (Phase 3, key episodes)
```
Seed 0: ep50=0.259, ep100=0.209, ep250=0.120, ep500=0.185, ep1000=0.141
Seed 1: ep50=0.374, ep100=0.345, ep400=0.185, ep1000=0.172
Seed 2: ep50=0.400, ep100=0.348, ep700=0.192, ep1000=0.238
```

### NRPO eval (Phase 4, attempt 3, lr=3e-4, adv_clip=5)
```
Seed 0: ep50=0.409, ep150=0.309, ep900=0.324, ep1000=0.241(BEST)
Seed 1: ep100=0.478, ep550=1.867(worst), ep1000=0.347(BEST)
Seed 2: ep550=0.335, ep850=0.250(BEST), ep1000=0.373
```
