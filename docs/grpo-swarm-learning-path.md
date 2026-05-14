# GRPO + Swarm 응용을 위한 학습 경로 전체 지도

> 모드 결합: `prerequisite-recap` (의존 그래프) + `foundations-to-applications` 0단계 (학습 경로). GRPO 자체와 swarm formation/control 응용까지 가는 데 필요한 개념을 단계별로 정리.

## 한 눈에 보는 의존 그래프

```
┌─ Stage 0 ─ 학부 수학 토대 (recap) ──────────────────────────┐
│   선형대수    다변수 미적분    확률론                         │
│        └────────┬─────────┘                               │
│                 ▼                                         │
│        최적화 기초 (gradient descent, convex/non-convex)    │
└──────────────────┬────────────────────────────────────────┘
                   ▼
┌─ Stage 1 ─ ML 기본기 ───────────────────────────────────────┐
│   신경망 → 역전파 → SGD/Adam → 손실 설계                   │
└──────────────────┬──────────────────────────────────────────┘
                   ▼
┌─ Stage 2 ─ RL 기초 ─────────────────────────────────────────┐
│   MDP → 정책 π → 가치함수 V,Q → Bellman 방정식             │
│                          ↓                                  │
│             Policy Gradient (REINFORCE)                     │
└──────────────────┬──────────────────────────────────────────┘
                   ▼
┌─ Stage 3 ─ Modern Policy Optimization ──────────────────────┐
│   Advantage → Actor-Critic → GAE                            │
│                  ↓                                          │
│   KL divergence → TRPO → PPO → ★ GRPO ★                     │
│                  ↓                                          │
│   (인접) DPO, RLHF                                          │
└──────────────────┬──────────────────────────────────────────┘
                   │
                   │      ┌─ Stage 4 (병렬) ─ Swarm/제어 기초 ──┐
                   │      │   그래프 이론 (Laplacian)            │
                   │      │   제어 이론 (Lyapunov 안정성)        │
                   │      │   게임 이론 (Nash, cooperative)      │
                   │      │   Consensus 알고리즘                 │
                   │      │   고전 swarm: Boids, Flocking        │
                   │      │   분산 시스템, 자기조직화            │
                   │      └────────────┬─────────────────────────┘
                   ▼                   ▼
┌─ Stage 5 ─ Multi-Agent RL (MARL) ───────────────────────────┐
│   Markov Game → CTDE → MADDPG → MAPPO → MA-GRPO 변종        │
│   Credit assignment, parameter sharing                      │
└──────────────────┬──────────────────────────────────────────┘
                   ▼
┌─ Stage 6 ─ GRPO ↔ Swarm 접목 ───────────────────────────────┐
│   Formation control (leader-follower, virtual structure,    │
│                     behavior-based, consensus-based)        │
│   Reward design for swarm (formation, collision, target)    │
│   Sim-to-real gap, scalability, partial observability       │
└─────────────────────────────────────────────────────────────┘
```

## Stage 0 — 학부 수학 토대 (Recap)

학부에서 다 배우신 내용 — 깊은 학습은 필요 없고 "어디서 쓰이는지"만 짚습니다.

### 선형대수 / Linear Algebra
- **벡터, 행렬, 내적, 노름 (norm)** — 정책 파라미터 $\theta$, gradient $\nabla_\theta$, 상태 표현이 모두 벡터.
- **고유분해 (eigendecomposition), SVD** — Fisher 정보 행렬, 자연 gradient에서 등장.
- **이차형식 (quadratic form)** — KL divergence의 2차 근사, trust region.
- **그래프의 라플라시안 행렬 (graph Laplacian)** — Stage 4 (consensus, swarm)의 핵심 도구.

### 다변수 미적분 / Multivariable Calculus
- **편미분, gradient $\nabla f$, Jacobian** — 모든 RL gradient 계산의 기초.
- **Chain rule** — 역전파 (backpropagation)의 본질.
- **Taylor 전개** — TRPO/PPO의 KL 근사가 2차 Taylor.

### 확률론 / Probability
- **확률분포, 밀도함수, 기댓값 $\mathbb{E}[\cdot]$** — RL 목적함수 자체가 기댓값.
- **조건부 확률, Bayes 정리** — 정책 $\pi(a|s)$의 본질이 조건부.
- **마르코프 성질 (Markov property)** — MDP의 'M'.

### 최적화 / Optimization
- **Gradient descent**: $\theta \leftarrow \theta - \eta \nabla \mathcal{L}$.
- **Convex vs non-convex** — 신경망/RL은 비볼록, 그래서 SGD 등 확률적 방법.
- **제약 있는 최적화 (Lagrangian)** — TRPO의 KL 제약, swarm 제어의 충돌 제약.

## Stage 1 — ML 기본기

### 신경망 / Neural Network
- 정책 $\pi_\theta$와 가치함수 $V_\phi$를 표현하는 함수 근사기.
- Swarm에서는 **GNN (Graph Neural Network)**이 표준 — 에이전트 간 관계를 그래프로 자연스럽게 표현.

### 역전파 / Backpropagation
- 손실 $\mathcal{L}$의 $\theta$에 대한 gradient를 효율적으로 계산.

### SGD / Adam — 확률적 옵티마이저
- 미니배치 gradient로 파라미터 업데이트. RL에서는 trajectory 또는 응답 그룹이 미니배치.

### 표현 학습 / Representation Learning
- 좋은 state encoder $\phi(s)$가 있으면 샘플 효율 ↑. Swarm에서는 GNN 기반 encoder가 표준.

## Stage 2 — RL 기초

### MDP / Markov Decision Process
- $(S, A, P, R, \gamma)$. 모든 RL의 출발점.
- Swarm에서는 보통 **POMDP (Partially Observable MDP)** — 각 에이전트가 전역 상태를 못 보고 자기 이웃만 봄.

### 정책 / Policy $\pi(a|s)$
- 상태 $s$에서 행동 $a$의 (확률) 분포. 파라미터 $\theta$로: $\pi_\theta$.

### 가치함수 / Value Function $V(s), Q(s,a)$
- 미래 누적 보상의 기댓값. Bellman 방정식이 둘을 잇는 핵심:

$$V^\pi(s) = \mathbb{E}_{a \sim \pi}[r(s,a) + \gamma V^\pi(s')]$$

### Policy Gradient Theorem & REINFORCE
- 정책 파라미터에 대한 gradient를 직접 계산:

$$\nabla_\theta J(\theta) = \mathbb{E}\!\left[\sum_t \nabla_\theta \log \pi_\theta(a_t|s_t)\, R_t\right]$$

- 모든 modern policy 방법의 출발점 — PPO, GRPO도 여기서 파생.

## Stage 3 — Modern Policy Optimization (GRPO 도착)

### Advantage / 우위 함수 $A(s,a) = Q(s,a) - V(s)$
- "이 행동이 평균보다 얼마나 좋았나". Variance reduction의 핵심.

### Actor-Critic
- Actor (정책 $\pi_\theta$) + Critic (가치 $V_\phi$)를 동시에 학습.

### GAE / Generalized Advantage Estimation
- Multi-step advantage 추정. 편향-분산 trade-off를 $\lambda$로 조절.

### KL Divergence $D_{\mathrm{KL}}(p \| q)$
- 두 분포의 비대칭 거리. **TRPO/PPO의 trust region**, **RLHF의 정규화** 핵심.

### TRPO → PPO
- "한 업데이트로 너무 멀리 가지 말자"의 두 가지 구현. PPO가 더 단순/실용적.

### ★ GRPO ★
- PPO의 가치 모델을 **그룹 평균 baseline**으로 대체. 메모리/학습비용 절감.

### (인접) DPO, RLHF
- DPO는 보상 모델 자체를 우회. RLHF는 PPO/GRPO/DPO를 사람 선호로부터 학습하는 응용.

## Stage 4 — Swarm/제어 기초 (Stage 2~3과 병렬 가능)

이 단계는 RL 라인과 **독립적**으로 시작 가능. RL을 swarm에 적용할 때 필요한 도메인 지식.

### 그래프 이론 / Graph Theory
- 에이전트를 노드, 통신/감지 관계를 엣지로 모델링.
- **그래프 라플라시안 $L = D - A$** (Degree matrix - Adjacency matrix) — consensus 동역학의 핵심:

$$\dot{x} = -L x \quad \Rightarrow \quad x \to \text{공통 평균값}$$

- 연결성 (connectivity)과 스펙트럼이 swarm 수렴 속도를 결정.

### 제어 이론 / Control Theory
- **상태공간 표현 $\dot{x} = f(x, u)$** — swarm 동역학의 표준 표기.
- **Lyapunov 안정성** — "에이전트들이 형성을 유지하는가"를 증명하는 도구. Lyapunov 함수 $V(x) > 0$, $\dot{V}(x) < 0$ → 안정.

### 게임 이론 / Game Theory
- **Nash equilibrium** — 다중 에이전트의 균형 개념.
- **Cooperative / non-cooperative** — swarm은 보통 cooperative (공통 목표).

### Consensus 알고리즘
- 분산 에이전트가 평균값에 합의하는 동역학. Olfati-Saber, Fax, Murray (2007) survey가 표준.

### 고전 Swarm 모델
- **Reynolds Boids (1987)** — 분리/정렬/응집 (separation/alignment/cohesion) 세 규칙. 모든 swarm 연구의 출발.
- **Flocking, schooling, herding** — 자연계 영감 (새, 물고기, 가축).

### 분산 시스템 / Distributed Systems 기초
- 동기/비동기 통신, 메시지 손실, 부분 관측. Swarm의 현실적 제약.

## Stage 5 — Multi-Agent RL (MARL)

### Markov Game (Stochastic Game)
- MDP의 다중 에이전트 일반화. 각 에이전트 $i$가 자기 정책 $\pi_i$, 자기 보상 $r_i$. 협력이면 보상 공유.

### CTDE / Centralized Training, Decentralized Execution
- 학습 시: 전역 정보 (다른 에이전트 정책, 전역 상태) 사용.
- 실행 시: 로컬 관측만으로 결정.
- **MARL의 표준 패러다임**. 실제 swarm 배치 가능성 확보.

### MADDPG, MAPPO
- **MADDPG (Lowe et al., 2017)** — 각 에이전트별 critic이 전역 정보 사용. CTDE 대표.
- **MAPPO (Yu et al., 2022)** — PPO를 multi-agent로. 단순한데 매우 강력하다고 보고.

### Multi-agent GRPO 변종 (활발한 연구 영역)
- GRPO의 group-relative baseline 아이디어를 multi-agent로 확장하는 시도.
- 사용자 응용은 이 영역의 응용 연구.

### Credit Assignment Problem
- 공통 보상이 주어졌을 때 누구의 기여인가? COMA (counterfactual multi-agent), value decomposition (QMIX) 등.

### Parameter Sharing
- 모든 에이전트가 같은 정책 네트워크 — 동질 (homogeneous) swarm의 표준. Sample efficiency ↑.

## Stage 6 — GRPO ↔ Swarm 접목

### Formation Control 패러다임 (사전 RL 없는 고전)
- **Leader-follower** — 한 리더 추종.
- **Virtual structure** — 형성 자체를 강체로 보고 그 강체를 제어.
- **Behavior-based** — Boids 스타일.
- **Consensus-based** — 그래프 라플라시안 기반.

### Swarm을 RL/GRPO 문제로 재구성
- **상태 $s$** = 자기 + 이웃의 상대 위치/속도 (보통 GNN 인코더).
- **행동 $a$** = 자기 가속도 또는 속도 명령.
- **보상 설계가 가장 어려움**:
  - 형성 보상 (목표 형성과의 거리)
  - 충돌 회피 보상 (음의 보상)
  - 목표 도달 보상 (전역 목표)
  - 에너지 효율 보상

### "Group"의 두 의미 — 헷갈리기 쉬운 지점
- (a) GRPO 원본의 group: 같은 prompt에 대한 **응답** 그룹.
- (b) Swarm의 group: **에이전트** 그룹.
- 둘은 다른 차원. Swarm에 GRPO 적용 시 보통 (a)는 "같은 swarm 시나리오에 대한 여러 trajectory 샘플", (b)는 "swarm 자체"로 분리해서 설계.

### 핵심 도전 (실전)
- **Scalability** — $N$이 커지면 (수백 개 드론) 차원 폭발.
- **Partial observability** — 각 에이전트가 전체 swarm을 못 봄.
- **Sim-to-real gap** — 시뮬에서 학습한 정책이 실제 로봇에서 실패.
- **Heterogeneity** — 에이전트가 다 같지 않을 때.

### 최근 연구 키워드 (검색용)
- "multi-agent GRPO", "GRPO formation control", "swarm RL with GRPO", "graph-based MARL"
- (이 영역은 빠르게 변하고 있어 직접 추천할 확실한 GRPO+swarm 논문은 본인 검색 권장.)

## 추천 학습 순서 (재학습자 + 응용 목적 기준)

| 단계 | 기간 | 무엇을 |
|------|-----|-------|
| 1 | 1-2주 | **Stage 0 quick recap**. 학부 책 통째로 X. 노드 단위로 검색해서 1시간씩. |
| 2 | 2-3주 | **Stage 1-2** — Sutton & Barto 1-13장 또는 OpenAI Spinning Up. |
| 3 | 1-2주 | **Stage 3** — PPO/GRPO 논문 직접. `paper-deep-dive` 모드 활용. |
| 4 (병렬) | 2-3주 | **Stage 4** — Olfati-Saber et al. (2007) survey + Boids 1편. 어휘만. |
| 5 | 2-3주 | **Stage 5** — MAPPO + MADDPG 논문. CTDE 이해가 핵심. |
| 6 | 지속 | **Stage 6** — 본인 응용을 작은 시뮬 (3-5 에이전트)부터. PettingZoo, Isaac Gym. |

## 추천 자료 (확실한 출처)

**책**:
- Sutton & Barto, *Reinforcement Learning: An Introduction*, 2nd ed. (2018) — RL 표준
- Bertsekas, *Reinforcement Learning and Optimal Control* (2019)
- Mesbahi & Egerstedt, *Graph Theoretic Methods in Multiagent Networks* (2010) — swarm/그래프 표준

**논문 (Stage 3-6 핵심)**:
- Schulman et al. (2017) "Proximal Policy Optimization Algorithms" — PPO
- Shao et al. (2024) "DeepSeekMath" — GRPO
- Reynolds (1987) "Flocks, Herds, and Schools" — Boids
- Olfati-Saber, Fax, Murray (2007) "Consensus and Cooperation in Networked Multi-Agent Systems"
- Lowe et al. (2017) "Multi-Agent Actor-Critic for Mixed Cooperative-Competitive Environments" — MADDPG
- Yu et al. (2022) "The Surprising Effectiveness of PPO in Cooperative Multi-Agent Games" — MAPPO

**실습 환경**:
- OpenAI Spinning Up (RL 입문 코드)
- PettingZoo (multi-agent gym)
- NVIDIA Isaac Gym / Isaac Lab (swarm 시뮬레이션)

## 다음 단계 — 어디부터 깊이 갈까요?

이 그래프에서 어느 노드부터 더 깊이 보실지에 따라 진행:

1. **Stage 4의 Consensus / 그래프 라플라시안** → swarm 수학적 토대. `intuition-first` 모드.
2. **Stage 5의 CTDE + MAPPO** → MARL 핵심. `paper-deep-dive` 모드 (MAPPO 논문).
3. **Stage 6의 Reward Design for Swarm** → 본인 응용에 가장 직접. `foundations-to-applications` 모드.
4. **Stage 0의 그래프 라플라시안 행렬** → 가장 깊은 토대부터. `prerequisite-recap`.
5. **GRPO를 multi-agent로 확장하는 최근 연구 정리** → 별도 deep-research 스킬.
