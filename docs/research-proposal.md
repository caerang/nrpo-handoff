# 연구 제안서
# NRPO: Neighbor-Relative Policy Optimization for Swarm Formation Control

> **버전**: 2026-05-21 (Phase 4 완료 후 업데이트)  
> **연구자**: Hyeongdo Lee  
> **상태**: Phase 4 부분 완료 (N=3 검증) / Phase 5 진행 중 (N=5 확장)

---

## 1. 연구 제목 및 한 줄 요약

**제목 후보**
- *NRPO: Neighbor-Relative Policy Optimization for Swarm Formation Control*
- *From Self-Baseline to Neighbor-Baseline: A Graph-Aware GRPO for Cooperative Swarm Formation*
- *Step-Level Spatial Advantage Estimation in Multi-Agent Swarm Reinforcement Learning*

**한 줄 요약**

> GRPO의 그룹 어드밴티지를 "같은 step의 공간 이웃 에이전트들"로 재정의함으로써 M²GRPO의 두 핵심 한계(per-agent self-baseline, episode-level credit)를 동시에 해결하고, 이 구조가 Graph Laplacian 기반 consensus 동역학과 수학적으로 동치임을 증명한다.

---

## 2. 배경 및 동기

### 2.1 연구 갭

Swarm formation control에 GRPO를 적용한 논문은 2026년 4월 기준 **M²GRPO (Feng et al., arXiv:2604.19404)** 가 유일하다. 이 논문은 G개 병렬 환경에서 동일 에이전트의 episodic return을 z-score 정규화해 critic 없이 multi-robot pursuit 문제를 해결했다. 그러나 다음 두 가지 구조적 한계를 가진다.

### 2.2 M²GRPO의 두 핵심 한계

**한계 (1): 그룹 = "자기 자신의 G개 환경"**

$$A^i_j = \frac{R^i_j - \bar{R}^i}{\mathrm{Std}_i(R) + \epsilon}, \quad \bar{R}^i = \frac{1}{G}\sum_{j=1}^{G} R^i_j$$

이 비교는 "에이전트 $i$가 평소 자기 자신 대비 잘했는가?"만 측정한다. 같은 환경에서 에이전트 $k$가 기여한 만큼이 $i$의 어드밴티지에 **전혀 반영되지 않는다**.

**한계 (2): Episode-level advantage — Sparse Credit**

에피소드 누적 return $R^i_j$를 사용하므로 "어느 step의 행동이 좋았는가"를 구분할 수 없다. 좋은 trajectory의 나쁜 step도 강화된다. Formation처럼 T=100 long-horizon 태스크에서 이 sparse credit 문제가 심각하다.

### 2.3 실험적 동기 확인 (Phase 2–3 결과)

동일 env_steps(50k) 기준 비교에서 M²GRPO의 한계가 정량적으로 확인됐다.

| 알고리즘 | 50k steps 결과 | 총 env steps |
|---------|--------------|------------|
| MAPPO (centralized critic) | **74.7% 감소** | 50k |
| M²GRPO (critic-free) | 43.2% 감소 | 50k |

MAPPO는 GAE(Generalized Advantage Estimation)로 step-level dense signal을 제공한다. M²GRPO는 같은 예산에서 31.5%p 낮은 성능을 보인다. 이것이 **step-level cross-agent advantage**의 필요성을 실험적으로 뒷받침한다.

---

## 3. 핵심 아이디어 — NRPO

### 3.1 알고리즘 정의

$$\boxed{A^i_{j,t} = \frac{r^i_{j,t} - \mu^{\mathcal{N}(i)}_{j,t}}{\sigma^{\mathcal{N}(i)}_{j,t} + \epsilon}}$$

| 기호 | 정의 |
|------|------|
| $r^i_{j,t}$ | 환경 $j$, step $t$에서 에이전트 $i$의 **즉시 보상** |
| $\mathcal{N}(i)$ | 에이전트 $i$의 공간 이웃 집합 |
| $\mu^{\mathcal{N}(i)}_{j,t}$ | 같은 step·환경에서 이웃들의 즉시 보상 평균 |
| $\sigma^{\mathcal{N}(i)}_{j,t}$ | 이웃들의 즉시 보상 표준편차 |

**M²GRPO와의 핵심 구조 차이**:

| | M²GRPO | NRPO |
|--|--------|------|
| **그룹 정의** | 에이전트 $i$의 G개 환경 | 환경 $j$, step $t$의 이웃 에이전트들 |
| **비교 방향** | 행렬의 열 (자기 자신 × 환경) | 행렬의 행 (에이전트 × 이웃) |
| **Baseline 의미** | "내가 평소에 받는 return" | "이웃들이 지금 이 순간 받는 보상" |
| **시간 해상도** | Episode-level | **Step-level** |
| **그래프 연결** | 없음 | Graph Laplacian $L_{rw}$와 수식 동치 |

### 3.2 M²GRPO 약점과의 1:1 대응

| M²GRPO 약점 | NRPO의 해결 방식 |
|-----------|----------------|
| 그룹 = 자기 자신 G trajectories → multi-agent credit 미분리 | 그룹 = 이웃 에이전트 → **cross-agent credit** 직접 분리 |
| Episode-level → sparse credit | Step-level → dense credit |
| 2D / 소규모 N 한정 | 이웃 그래프는 sparse → N-scalability 자연스러움 |
| KL 정규화 부재 | KL-to-reference 추가 (Ablation 3) |

---

## 4. 이론적 근거 — Graph Laplacian 동치

### 4.1 명제

비가중치 무향 그래프 $G=(V,E)$에서 정규화 Random Walk 라플라시안 $L_{rw} = I - D^{-1}A$에 대해:

$$r^i_{j,t} - \mu^{\mathcal{N}(i)}_{j,t} = (L_{rw}\,\mathbf{r}_{j,t})_i$$

**증명 (요약)**:

$$
(L_{rw}\,\mathbf{r})_i = r_i - \frac{1}{d_i}\sum_{k \in \mathcal{N}(i)} r_k = r_i - \mu^{\mathcal{N}(i)}
\quad \square
$$

이 동치는 단순한 알고리즘 선택이 아님을 의미한다. NRPO의 어드밴티지 분자는 **formation 제어 이론 30년의 consensus 동역학**과 같은 구조다.

### 4.2 Consensus 동역학 연결

연속시간 Consensus 동역학:
$$\dot{\mathbf{x}} = -L_{rw}\,\mathbf{x} \implies \dot{x}_i = -(x_i - \mu^{\mathcal{N}(i)}_x)$$

**NRPO의 학습 신호는**: 에이전트 $i$에게 "이웃 평균 보상보다 더 받은 만큼 강화"하라고 지시한다. 이것은 formation control에서 모든 에이전트가 이웃 평균으로 수렴하도록 만드는 consensus 동역학을 RL 신호로 옮긴 것이다.

세 해석이 동일한 수식에서 만난다:
$$\underbrace{r^i - \mu^{\mathcal{N}(i)}}_{\text{NRPO 분자}} = \underbrace{(L_{rw}\,\mathbf{r})_i}_{\text{라플라시안 필터링}} = \underbrace{-\dot{r}^i\big|_{\dot{\mathbf{r}}=-L_{rw}\mathbf{r}}}_{\text{Consensus 동역학}}$$

이 연결이 "단순한 PPO를 GRPO로 갈아끼움"과 구별되는 **algorithmic novelty의 핵심 근거**다.

---

## 5. 실험 결과 (현재까지)

### 5.1 Phase 2: MAPPO Baseline (N=3, 50k env steps)

| Seed | Init | Final | 감소율 |
|------|------|-------|--------|
| 0 | 0.607m | 0.099m | **83.6%** ✅ |
| 1 | 0.620m | 0.230m | **62.9%** ✅ |
| 2 | 0.594m | 0.133m | **77.7%** ✅ |
| **평균** | 0.607m | 0.154m | **74.7%** |

### 5.2 Phase 3: M²GRPO (N=3, 1000k env steps)

| Seed | Init | Final | 감소율 |
|------|------|-------|--------|
| 0 | 0.607m | 0.141m | **76.7%** ✅ |
| 1 | 0.620m | 0.172m | **72.2%** ✅ |
| 2 | 0.594m | 0.238m | **60.0%** ✅ |
| **평균** | 0.607m | 0.184m | **69.6%** |

### 5.3 Phase 4: NRPO N=3 Full Graph (1000k env steps, best eval 기준)

| Seed | Init | Best | Best 감소율 | Final | 판정 |
|------|------|------|------------|-------|------|
| 0 | 0.607m | 0.241m (ep1000) | **60.3%** | 0.241m | ✅ |
| 1 | 0.620m | 0.347m (ep1000) | **44.1%** | 0.347m | ❌ |
| 2 | 0.594m | 0.250m (ep850)  | **57.9%** | 0.373m | ✅ |

**2/3 seeds PASS** (best eval 기준).

### 5.4 샘플 효율 비교 (동일 env_steps)

| env steps | MAPPO | M²GRPO | NRPO N=3 |
|-----------|-------|--------|---------|
| 50k | **74.7%** | 43.2% | ≈0%* |
| 100k | — | 50.5% | 15.9% |
| 1,000k | — | **69.6%** | 54.1% (best) |

*NRPO는 초기 50k steps에서 불안정 (warm-up 구간 존재)

### 5.5 Phase 4의 핵심 발견: Signal Degradation

NRPO에서만 나타나는 고유한 불안정성이 발견됐다:

$$\text{좋은 정책} \to r^k \text{ 유사} \to \sigma(\{r^k : k\in\mathcal{N}(i)\}) \approx 0 \to A^i \to \text{noise} \to \text{policy drift}$$

**메커니즘**: Formation이 잘 유지되면 이웃 에이전트들의 즉시 보상이 모두 비슷해진다. 결과적으로 NRPO 어드밴티지의 분모 $\sigma \to 0$이 되어 advantage가 랜덤 노이즈로 변하고, 정책이 좋은 상태에서 이탈한다.

이 발견은 **NRPO의 약점인 동시에 논문 contribution**이다:
- Step-level advantage의 구조적 한계 규명
- KL regularization과 역할 기반 이웃 정의의 필요성 실험적 동기화
- N 증가에 따른 완화 여부 검증 (H1 가설의 새로운 dimension)

---

## 6. 검증할 가설

### H1: 이웃 baseline이 self-baseline보다 sample efficient하다

$$\text{NRPO} \xrightarrow{\text{같은 env steps}} \text{더 낮은 formation error vs. M²GRPO}$$

**검증 방법**: N=3,5,7에서 equal env-steps 기준 학습 곡선 비교.  
**N=3 결과**: H1 지지 안 됨 (NRPO < M²GRPO). 원인: Signal Degradation + 소규모 이웃.  
**예상**: N≥5에서 이웃 수 증가 → std 안정 → H1 성립.

### H2: Step-level advantage가 episode-level보다 long-horizon에서 유리하다

**검증 방법**: T=50, 100, 200에서 NRPO vs M²GRPO 비교.  
**예상**: T가 길수록 NRPO 우위. T=25(M²GRPO 원본)에서는 차이 작음.

### H3: 이웃 그래프의 Fiedler value와 학습 속도는 양의 상관을 가진다

$$\lambda_2(L) \uparrow \implies \text{NRPO 수렴 속도} \uparrow$$

**검증 방법**: Full graph / Ring / Star 등 다양한 topology에서 학습 속도 측정.  
**예상**: Connectivity 높을수록(Fiedler value↑) NRPO advantage의 분산 안정 → 빠른 수렴.

---

## 7. 남은 실험 계획

### 7.1 즉시 진행 — N=5 NRPO (메인 가설 검증)

```bash
# NRPO N=5 (full graph, 이웃 4명)
docker compose run --rm swarm-grpo bash -c \
  "for seed in 0 1 2; do python src/train_nrpo.py --seed \$seed --n_agents 5; done"

# M²GRPO N=5 (baseline 비교용)
docker compose run --rm swarm-grpo bash -c \
  "for seed in 0 1 2; do python src/train_m2grpo.py --seed \$seed --n_agents 5; done"
```

**기대**: 이웃 4명 → std 추정 안정 → Signal Degradation 완화 → H1 성립.  
**N=5 formation 기하**: Leader(0,0) / F1(-1,+0.7) / F2(-1,-0.7) / F3(-2,+1.4) / F4(-2,-1.4)

### 7.2 Ablation 실험

| Ablation | 내용 | 목적 |
|---------|------|------|
| **Abl-1**: 이웃 정의 | Full graph vs Role-based (팔로워끼리만) | N=3 한계 원인 분리 |
| **Abl-2**: Step vs Episode | NRPO vs NRPO(episode) | H2 가설 직접 검증 |
| **Abl-3**: KL regularization | NRPO + KL(π_θ∥π_ref) | Signal Degradation 알고리즘 해결 |

### 7.3 메인 실험 (Week 5–6)

| 실험 | 설정 | 목적 |
|------|------|------|
| N=3,5,7 비교 | 3 알고리즘 × 3N × 3 seeds | Sample efficiency vs N 곡선 |
| OOD generalization | N=3 학습 → N=5 zero-shot eval | NRPO의 transfer 능력 |

---

## 8. 예상 결과 시나리오

### Best case (확률 ~30%)

N≥5에서 NRPO가 M²GRPO 대비 sample efficiency 30%+ 개선, OOD generalization 명확한 우위.  
→ **ICRA 2027 / IROS 2027 / AAMAS 2027** (2026.09 deadline)

### Mid case (확률 ~50%)

N≥5에서 일부 setting 우위 + Signal Degradation ↔ KL reg ablation이 논문의 contribution.  
→ **RA-L (IEEE Robotics and Automation Letters)** 또는 Workshop paper. arXiv 우선 게시.

### Worst case (확률 ~20%)

NRPO가 N=3,5,7 모두에서 유의미한 우위 없음.  
→ **Plan B**: MAPPO / M²GRPO / NRPO / 기존 MARL 알고리즘을 동일 formation benchmark에 체계적으로 비교하는 **Benchmark paper**. Signal Degradation의 이론적 분석이 contribution.

---

## 9. 논문 구성 초안

```
Title: NRPO: Neighbor-Relative Policy Optimization for Swarm Formation Control

1. Introduction
   - Swarm formation as cooperative MARL
   - GRPO의 multi-agent 확장 흐름 (M²GRPO)
   - M²GRPO의 두 한계: self-baseline + episode-level credit
   - Contribution: (a) NRPO 제안, (b) Graph Laplacian 동치 증명,
                   (c) Signal Degradation 발견 + 완화 방법,
                   (d) Formation benchmark

2. Background
   - MDP, Dec-POMDP, CTDE
   - GRPO and multi-agent extensions
   - Graph Laplacian and consensus dynamics

3. NRPO Algorithm
   3.1 Neighbor-relative advantage 정의
   3.2 Graph Laplacian 동치 (proposition + proof)
   3.3 Signal Degradation: 수렴 후 불안정성 메커니즘
   3.4 Algorithm pseudocode

4. Experiments
   4.1 Setup: V-formation, N=3,5,7
   4.2 Main results (sample efficiency vs N)
   4.3 Ablations
   4.4 Signal Degradation 분석

5. Discussion
   6. Conclusion + Future Work
```

---

## 10. 관련 문서

| 문서 | 역할 |
|------|------|
| `docs/nrpo-laplacian-proof.md` | Graph Laplacian 동치 완전 증명 |
| `docs/experiment-report-phase2-3.md` | MAPPO / M²GRPO 실험 상세 |
| `docs/comparison-3way-mappo-m2grpo-nrpo.md` | 3-way 비교 결과 + 시사점 |
| `docs/devlog-phase4-nrpo.md` | NRPO N=3 디버깅 이력 + Signal Degradation 발견 |
| `docs/quick_review/m2grpo-paper-deep-dive.md` | M²GRPO 논문 분석 (약점 5개) |
| `docs/quick_review/2402.03300_DeepSeekMath_GRPO.md` | GRPO 원논문 분석 |
| `CLAUDE.md` | 코드베이스 현황 + 실험 결과 요약 |

---

## 11. 연구 일정 (업데이트)

| 주차 | 작업 | 상태 |
|------|------|------|
| Week 1 | 환경 + MAPPO sanity check | ✅ 완료 |
| Week 2 | M²GRPO baseline 구현 | ✅ 완료 |
| Week 3 | NRPO 핵심 구현 (N=3) | ✅ 완료 (2/3 seeds PASS) |
| **Week 4** | **N=5 실험 + 1차 비교** | 🔄 진행 중 |
| Week 5 | N=3,5,7 main experiments | 🔲 예정 |
| Week 6 | Ablations (이웃 정의, KL reg) | 🔲 예정 |
| Week 7 | 분석 + 시각화 + 실패 케이스 | 🔲 예정 |
| Week 8 | 논문 작성 + arXiv 게시 | 🔲 예정 |

**투고 목표**: arXiv preprint 2026년 8-9월 → ICRA 2027 (2026.09 deadline) 또는 RA-L
