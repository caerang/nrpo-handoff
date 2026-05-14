# Actor-Critic 알고리즘 완전 분해

> 모드: `foundations-to-applications` + `intuition-first` (concept-tutor 스킬).
> 학부 RL 기초가 흐릿한 재학습자용. GRPO / swarm RL의 직접 선행 개념.

---

## 0. 선행 개념 지도 (읽기 전에 알아야 할 것들)

Actor-Critic을 이해하려면 아래 개념들이 어느 정도 머릿속에 있어야 합니다. 완전히 모르면 막히는 지점이 생기니, 흐릿하다면 해당 항목을 먼저 복습하세요.

| 선행 개념 | 핵심 질문 | 왜 필요한가 |
|-----------|-----------|------------|
| **MDP** (Markov Decision Process) | 에이전트-환경 상호작용을 어떻게 수식화하나? | AC 전체가 MDP 위에서 정의됨 |
| **Policy / 정책** $\pi(a\|s)$ | 상태 → 행동 확률을 어떻게 표현하나? | Actor 자체가 정책 |
| **Value Function / 가치 함수** $V(s)$, $Q(s,a)$ | "이 상태/행동이 얼마나 좋은가"를 어떻게 수치화하나? | Critic의 출력 |
| **Return / 수익** $G_t$ | 미래 보상의 누적 합산 방식 | Critic이 학습하는 타겟 |
| **Policy Gradient / 정책 경사** | 정책 파라미터를 어떤 방향으로 업데이트하나? | Actor 업데이트의 기반 |
| **Bootstrapping** | 추정값으로 추정값을 업데이트하는 방식 | TD 타겟 계산에 사용 |
| **REINFORCE** | Monte Carlo 기반 정책 경사 알고리즘 | AC의 바로 직전 알고리즘 |

---

## 1. 직관 — "심판이 있는 배우"

### REINFORCE의 한계부터 시작

REINFORCE를 먼저 이해하면 Actor-Critic이 왜 나왔는지 바로 보입니다.

**REINFORCE 동작 방식**:
1. 에이전트가 에피소드를 **끝까지** 진행한다.
2. 끝나고 나서 전체 수익 $G_t$를 계산한다.
3. 수익이 높으면 해당 행동들의 확률을 올린다.

**문제**: 에피소드가 끝날 때까지 기다려야 합니다. 체스 1000수를 두고 나서야 "어느 수가 좋았나"를 학습한다는 뜻. **분산(variance)**이 극도로 큽니다.

> 비유: 축구 경기가 끝난 뒤에야 코치가 선수에게 피드백 주는 것. 중간에 잘못된 패스를 했어도, 우연히 이겼다면 그 패스도 칭찬받습니다.

### 왜 REINFORCE의 분산이 큰가? — 3가지 원인 해부

"분산이 크다"는 말은 **같은 정책으로 에피소드를 여러 번 돌려도 $G_t$가 매번 크게 달라진다**는 뜻입니다. 이유는 세 가지가 겹쳐서 발생합니다.

---

#### 원인 1. 수익 $G_t$는 **여러 확률 변수의 합**

REINFORCE가 학습 신호로 사용하는 수익:

$$G_t = r_t + \gamma r_{t+1} + \gamma^2 r_{t+2} + \cdots + \gamma^{T-t} r_T$$

이것은 에피소드 안의 **모든 미래 보상을 합산한 값**입니다. 각 보상 $r_{t+k}$는 그 시점의 환경과 정책에 의한 확률 변수입니다.

독립적인 확률 변수 $T$개의 합의 분산은 다음과 같이 누적됩니다:

$$\text{Var}[G_t] = \sum_{k=0}^{T-t} \gamma^{2k}\, \text{Var}[r_{t+k}]$$

> **핵심**: 에피소드가 길수록($T$가 클수록) 더 많은 분산이 쌓입니다. 100수짜리 게임보다 1000수짜리 게임에서 $G_t$의 흔들림이 훨씬 큽니다.

---

#### 원인 2. 환경과 정책의 **확률성(stochasticity)**이 에피소드 내내 누적

현실의 RL 환경은 두 군데서 무작위성이 발생합니다:

| 무작위 원천 | 설명 | 예시 |
|------------|------|------|
| **환경 확률성** | 같은 행동을 해도 환경이 다른 결과를 냄 | 같은 패스를 해도 상대방이 다르게 반응 |
| **정책 확률성** | $\pi_\theta(a\|s)$가 확률 분포 → 매번 다른 행동 선택 | 같은 상황에서 50% 확률로 A를, 50%로 B를 선택 |

이 두 무작위성이 에피소드 전체 스텝에 걸쳐 **곱셈처럼 누적**됩니다. 1번 주사위를 던지는 것보다 100번 던진 결과의 합이 훨씬 더 흔들리는 것과 같습니다.

---

#### 원인 3. **크레딧 배분 문제 (Credit Assignment Problem)**

이것이 가장 직관적으로 이해하기 쉬운 원인입니다.

**문제 상황**: 에피소드 50번째 스텝에서 에이전트가 "좋은 행동"을 했습니다. 그런데 그 이후 100번의 스텝에서 운이 나빠서 보상이 좋지 않았고, 결국 최종 수익 $G_{50}$은 낮게 나왔습니다.

REINFORCE는 이 $G_{50}$을 그대로 학습 신호로 사용하므로:

> "50번째 행동 → 낮은 수익 → 50번째 행동의 확률을 낮춰라"

하지만 50번째 행동 자체는 좋은 행동이었습니다. **뒤에 일어난 운 나쁜 사건들이 앞선 좋은 행동의 평가를 오염시킨 것**입니다.

반대 경우도 마찬가지입니다 — 나쁜 행동이었어도 그 뒤에 운 좋은 사건들이 이어지면 오히려 칭찬을 받습니다.

```
에피소드 타임라인:
t=0  t=1  t=2  ...  t=50       t=51  t=52  ...  t=150
행동  행동  행동      [좋은 행동]  운나쁜  운나쁜      에피소드 끝

G_50 = r_50 + γ·r_51 + γ²·r_52 + ... (운나쁜 보상들의 합)

→ G_50 값이 낮음 → REINFORCE: "t=50 행동이 나빴다" ← 틀린 판단!
```

이 "어떤 행동이 최종 결과에 진짜로 기여했는가"를 알기 어려운 문제를 **크레딧 배분 문제**라고 부릅니다.

---

#### 세 원인의 합산 효과

| 원인 | 발생 지점 | 분산에 미치는 영향 |
|------|-----------|------------------|
| 수익이 여러 보상의 합 | $G_t$ 계산 자체 | 에피소드 길이에 비례해 누적 |
| 환경·정책 확률성 | 매 스텝 | 모든 스텝의 노이즈가 $G_t$에 합산 |
| 크레딧 배분 오염 | 에피소드 끝 집계 | 무관한 사건이 관련 행동 평가를 왜곡 |

세 가지가 모두 같은 방향으로 $G_t$를 요동치게 만들기 때문에, REINFORCE의 학습 신호는 "진짜 좋은 행동인가"보다 "그 뒤에 우연히 운이 좋았는가"에 더 많이 좌우됩니다. 수백~수천 에피소드를 평균 내야 겨우 올바른 방향이 드러날 정도로 노이즈가 큽니다.

Actor-Critic은 이 문제를 **에피소드 끝을 기다리지 않고 즉각적인 TD 오차 $\delta_t$로 신호를 대체**함으로써 원인 1·2·3을 동시에 완화합니다.

---

### Actor-Critic의 아이디어

**Actor-Critic**은 이 문제를 "**즉각적인 심판**"으로 해결합니다.

- **Actor (행위자)**: 실제로 행동을 선택하는 정책 $\pi_\theta$. 무대 위의 배우.
- **Critic (비평가)**: 각 상태/행동이 얼마나 좋은지 평가하는 가치 함수 $V_\phi$ 또는 $Q_\phi$. 코치.

> 비유: 배우가 즉흥 연기를 하면, 심판(Critic)이 매 장면마다 "지금 연기가 평균보다 좋다/나쁘다"를 실시간으로 점수를 매깁니다. 배우(Actor)는 이 실시간 점수를 보고 다음 장면에서 전략을 수정합니다.

**핵심 분업**:

| 역할 | 담당 | 학습 타겟 |
|------|------|-----------|
| **Actor** | "어떻게 행동할까?" 결정 | 정책 파라미터 $\theta$ |
| **Critic** | "그 행동이 얼마나 좋은가?" 평가 | 가치 파라미터 $\phi$ |

---

## 2. 선행 지식 심화 — Critic이 학습하는 것들

### 2.1 가치 함수 (Value Function)

**상태 가치 함수 / State-Value Function** $V^\pi(s)$:
정책 $\pi$를 따를 때, 상태 $s$에서 시작해 얻을 수 있는 **기대 누적 보상**.

$$V^\pi(s) = \mathbb{E}_\pi\!\left[\sum_{k=0}^{\infty} \gamma^k r_{t+k} \;\Big|\; s_t = s\right]$$

**행동 가치 함수 / Action-Value Function** $Q^\pi(s,a)$:
상태 $s$에서 행동 $a$를 하고 이후 $\pi$를 따를 때의 기대 누적 보상.

$$Q^\pi(s,a) = \mathbb{E}_\pi\!\left[\sum_{k=0}^{\infty} \gamma^k r_{t+k} \;\Big|\; s_t = s,\, a_t = a\right]$$

**둘의 관계**:

$$V^\pi(s) = \sum_a \pi(a|s)\, Q^\pi(s,a)$$

### 2.2 할인 계수 (Discount Factor) $\gamma$

$$\gamma \in [0,\, 1)$$

- $\gamma = 0$: 당장의 보상만 봄 (근시안)
- $\gamma \to 1$: 먼 미래 보상도 같은 비중으로 봄

**직관**: 오늘 받는 100만원 > 1년 후 받는 100만원. 미래일수록 불확실하고 할인됩니다.

### 2.3 벨만 방정식 (Bellman Equation)

Critic이 $V$를 학습하는 이론적 뼈대.

$$V^\pi(s) = \sum_a \pi(a|s) \sum_{s'} p(s'|s,a)\bigl[r(s,a,s') + \gamma\, V^\pi(s')\bigr]$$

| 항 | 설명 |
|----|------|
| $\pi(a\|s)$ | 상태 $s$에서 행동 $a$를 선택할 확률 |
| $p(s'\|s,a)$ | 환경 전이 확률: $(s,a)$에서 $s'$로 갈 확률 |
| $r(s,a,s')$ | 전이 시 받는 즉각적 보상 |
| $\gamma\, V^\pi(s')$ | 다음 상태 가치의 할인 값 — **bootstrapping** |

### 2.4 TD 오차 (Temporal Difference Error) — Critic의 학습 신호

**TD 타겟 / TD Target**:

$$\hat{y}_t = r_t + \gamma\, V_\phi(s_{t+1})$$

**TD 오차**:

$$\delta_t = r_t + \gamma\, V_\phi(s_{t+1}) - V_\phi(s_t)$$

| 항 | 설명 |
|----|------|
| $r_t$ | 시점 $t$에서 실제로 받은 보상 |
| $\gamma\, V_\phi(s_{t+1})$ | 다음 상태의 할인된 가치 추정값 (bootstrapping) |
| $V_\phi(s_t)$ | 현재 상태의 가치 추정값 |
| $\delta_t$ | 예상보다 잘됐으면 양수, 못됐으면 음수 |

> 직관: "나는 이 상태에서 10점을 기대했는데, 실제로 받은 즉각 보상 + 다음 상태 기대치를 합치면 13점이다. → 내 기대가 낮았다. $\delta_t = +3$."

### 2.5 어드밴티지 (Advantage) $A(s,a)$

$$A^\pi(s,a) = Q^\pi(s,a) - V^\pi(s)$$

| 항 | 설명 |
|----|------|
| $Q^\pi(s,a)$ | 이 상태에서 이 특정 행동을 했을 때의 기대 수익 |
| $V^\pi(s)$ | 이 상태에서 정책 평균적으로 기대되는 수익 (기준선 / Baseline) |
| $A^\pi(s,a)$ | "이 행동이 평균보다 얼마나 좋은가" |

- $A > 0$: 이 행동은 평균보다 좋음 → Actor가 확률을 올려야 함
- $A < 0$: 이 행동은 평균보다 나쁨 → Actor가 확률을 내려야 함
- $A = 0$: 평균적인 행동

**실제 구현에서 TD 오차로 어드밴티지를 추정**:

$$A(s_t, a_t) \approx \delta_t = r_t + \gamma\, V_\phi(s_{t+1}) - V_\phi(s_t)$$

이 등식이 성립하는 이유: 1-step TD 오차는 1-step 어드밴티지의 불편 추정량.

---

## 3. 형식 — Actor-Critic 수식 완전 정의

### 3.1 목적 함수 (Objective Function)

Actor가 최대화하려는 목표:

$$J(\theta) = \mathbb{E}_{\pi_\theta}\!\left[\sum_{t=0}^{T} \gamma^t r_t\right] = \mathbb{E}_{s_0}\!\left[V^{\pi_\theta}(s_0)\right]$$

| 항 | 설명 |
|----|------|
| $\theta$ | Actor(정책 네트워크)의 파라미터 |
| $\pi_\theta$ | 파라미터 $\theta$에 의해 정의되는 정책 |
| $r_t$ | 시점 $t$의 보상 |
| $\gamma^t$ | 시점 $t$의 할인 계수 |
| $V^{\pi_\theta}(s_0)$ | 초기 상태에서의 기대 수익 |

### 3.2 Policy Gradient Theorem

Actor 업데이트의 이론적 근거:

$$\nabla_\theta J(\theta) = \mathbb{E}_{\pi_\theta}\!\left[\nabla_\theta \log \pi_\theta(a_t|s_t) \cdot Q^{\pi_\theta}(s_t, a_t)\right]$$

**Advantage 버전** (분산 감소를 위해 $V$를 baseline으로 뺌):

$$\nabla_\theta J(\theta) = \mathbb{E}_{\pi_\theta}\!\left[\nabla_\theta \log \pi_\theta(a_t|s_t) \cdot A^{\pi_\theta}(s_t, a_t)\right]$$

| 항 | 설명 |
|----|------|
| $\nabla_\theta \log \pi_\theta(a_t\|s_t)$ | **Score function**: 파라미터 $\theta$ 방향으로 이 행동의 확률이 얼마나 변하는가 |
| $A^{\pi_\theta}(s_t, a_t)$ | **가중치**: 이 행동이 평균보다 좋으면 양수(확률 올려), 나쁘면 음수(확률 내려) |

> 핵심 직관: "행동의 로그 확률을 올리거나 내리는 방향으로 파라미터를 업데이트하되, 그 크기는 그 행동이 얼마나 평균보다 좋고 나쁜가에 비례한다."

### 3.3 Actor 업데이트 (경사 상승 / Gradient Ascent)

$$\theta \leftarrow \theta + \alpha_\theta \cdot \nabla_\theta \log \pi_\theta(a_t|s_t) \cdot \delta_t$$

| 항 | 설명 |
|----|------|
| $\alpha_\theta$ | Actor의 학습률 (learning rate) |
| $\nabla_\theta \log \pi_\theta(a_t\|s_t)$ | 현재 행동의 score function |
| $\delta_t$ | TD 오차 (어드밴티지의 추정값으로 사용) |

### 3.4 Critic 업데이트 (경사 하강 / Gradient Descent)

$$\phi \leftarrow \phi - \alpha_\phi \cdot \nabla_\phi \left[V_\phi(s_t) - \hat{y}_t\right]^2$$

MSE (평균 제곱 오차) 손실의 경사 하강:

$$\phi \leftarrow \phi + \alpha_\phi \cdot \delta_t \cdot \nabla_\phi V_\phi(s_t)$$

| 항 | 설명 |
|----|------|
| $\alpha_\phi$ | Critic의 학습률 |
| $V_\phi(s_t)$ | 현재 상태 가치 추정값 (Critic의 출력) |
| $\hat{y}_t = r_t + \gamma\, V_\phi(s_{t+1})$ | TD 타겟 (업데이트 목표값) |
| $\delta_t$ | TD 오차 = $\hat{y}_t - V_\phi(s_t)$ |

### 3.5 전체 알고리즘 (1-step Actor-Critic)

```
초기화: θ (Actor 파라미터), φ (Critic 파라미터)
반복:
  s_t 관찰
  a_t ~ π_θ(·|s_t)          ← Actor가 행동 샘플링
  s_{t+1}, r_t ← 환경 실행

  δ_t = r_t + γ V_φ(s_{t+1}) - V_φ(s_t)   ← Critic이 TD 오차 계산

  θ ← θ + α_θ · δ_t · ∇_θ log π_θ(a_t|s_t)  ← Actor 업데이트
  φ ← φ + α_φ · δ_t · ∇_φ V_φ(s_t)           ← Critic 업데이트

  s_t ← s_{t+1}
```

---

## 4. 재직관 — 왜 Actor-Critic이 작동하는가

### REINFORCE와의 비교

| | REINFORCE | Actor-Critic |
|--|-----------|-------------|
| **업데이트 시점** | 에피소드 끝 (Monte Carlo) | 매 스텝 (TD, online) |
| **가중치 신호** | 전체 수익 $G_t$ (고분산) | TD 오차 $\delta_t$ (저분산) |
| **Critic 필요** | 없음 | 있음 (별도 네트워크) |
| **Bias** | 없음 (unbiased) | 있음 (bootstrapping 편향) |
| **분산 (Variance)** | 높음 | 낮음 |
| **수렴 속도** | 느림 | 빠름 |

> **Bias-Variance 트레이드오프**: REINFORCE는 에피소드 끝까지 실제 보상을 기다리므로 불편 추정량 (unbiased). Actor-Critic은 $V_\phi$로 미래를 예측(bootstrapping)하므로 $V_\phi$가 틀리면 편향(bias)이 생김. 대신 분산이 크게 줄어 실용적으로 훨씬 빠름.

### 두 네트워크의 역할 분담 재정리

```
환경
  │
  │ s_t                        ┌─────────────────┐
  ├──────────────────────────→ │   Actor π_θ     │
  │                            │ (정책 네트워크)  │
  │                            └────────┬────────┘
  │                                     │ a_t
  │ ← r_t, s_{t+1} ──────────────────────┘
  │
  │ s_t, r_t, s_{t+1}         ┌─────────────────┐
  └──────────────────────────→ │  Critic V_φ     │
                               │ (가치 네트워크)  │
                               └────────┬────────┘
                                        │ δ_t (TD 오차)
                                        │
                          ┌─────────────┴────────────┐
                          ↓                          ↓
                   Actor θ 업데이트          Critic φ 업데이트
```

---

## 5. 주요 변형들

### 5.1 A2C (Advantage Actor-Critic)

Advantage 함수를 명시적으로 사용하는 동기(synchronous) 버전.

$$\mathcal{L}^{\text{actor}}(\theta) = -\mathbb{E}\!\left[\log \pi_\theta(a_t|s_t) \cdot A_t\right]$$

$$\mathcal{L}^{\text{critic}}(\phi) = \mathbb{E}\!\left[(V_\phi(s_t) - G_t)^2\right]$$

$$\mathcal{L}^{\text{entropy}}(\theta) = -\beta\, \mathbb{E}\!\left[\sum_a \pi_\theta(a|s_t) \log \pi_\theta(a|s_t)\right]$$

**전체 손실**:

$$\mathcal{L}(\theta, \phi) = \mathcal{L}^{\text{actor}} + c_1 \mathcal{L}^{\text{critic}} - c_2 \mathcal{L}^{\text{entropy}}$$

| 항 | 설명 |
|----|------|
| $c_1$ | Critic 손실 가중치 (보통 0.5) |
| $c_2$ | 엔트로피 정규화 가중치 |
| $\mathcal{L}^{\text{entropy}}$ | 탐색(exploration) 장려 항: 정책이 너무 결정론적이 되는 것을 방지 |

### 5.2 A3C (Asynchronous Advantage Actor-Critic)

Mnih et al. (2016). A2C의 비동기 버전. 여러 워커 에이전트가 병렬로 다른 환경에서 경험을 쌓고, 공유 글로벌 네트워크를 비동기로 업데이트.

$$\theta_{\text{global}} \leftarrow \theta_{\text{global}} - \alpha \nabla_\theta \mathcal{L}(\theta_i)$$

**장점**: 다양한 경험 → 상관관계 감소 → 더 안정적 학습.

### 5.3 GAE (Generalized Advantage Estimation)

Schulman et al. (2016). TD 오차의 가중 평균으로 어드밴티지를 추정해 bias-variance 트레이드오프를 $\lambda$로 제어.

$$A_t^{\text{GAE}(\gamma,\lambda)} = \sum_{l=0}^{\infty} (\gamma\lambda)^l \delta_{t+l}$$

| 파라미터 | 설명 |
|---------|------|
| $\lambda = 0$ | 순수 1-step TD → 낮은 분산, 높은 편향 |
| $\lambda = 1$ | Monte Carlo → 높은 분산, 낮은 편향 |
| $\lambda \in (0,1)$ | 트레이드오프 조절 |

**PPO는 GAE로 어드밴티지를 계산하고, GRPO는 그룹 통계로 어드밴티지를 계산합니다.**

### 5.4 SAC (Soft Actor-Critic)

최대 엔트로피 프레임워크. 보상을 최대화하는 동시에 정책의 엔트로피도 최대화.

$$J(\theta) = \mathbb{E}\!\left[\sum_t \gamma^t \bigl(r_t + \alpha H(\pi(\cdot|s_t))\bigr)\right]$$

| 항 | 설명 |
|----|------|
| $H(\pi(\cdot\|s_t))$ | 상태 $s_t$에서의 정책 엔트로피 |
| $\alpha$ | 온도 파라미터 (엔트로피-보상 트레이드오프) |

---

## 6. 특징 및 장단점 정리

### 장점

| 장점 | 설명 |
|------|------|
| **낮은 분산** | TD bootstrapping으로 REINFORCE 대비 분산 크게 감소 |
| **온라인 학습** | 에피소드 종료 없이 매 스텝 업데이트 가능 |
| **연속 행동 공간** | 이산/연속 행동 모두 자연스럽게 처리 |
| **확장성** | A3C처럼 병렬화, 분산 학습 가능 |

### 단점 / 주의 사항

| 단점 | 설명 |
|------|------|
| **두 네트워크 학습** | Actor와 Critic을 동시에 학습 → 불안정할 수 있음 |
| **Bootstrapping 편향** | Critic이 틀리면 Actor 업데이트도 틀림 (오류 전파) |
| **하이퍼파라미터 민감** | $\alpha_\theta$, $\alpha_\phi$, $\gamma$, $\lambda$ 등 조율 필요 |
| **두 학습률 불균형** | Critic이 충분히 학습되기 전에 Actor가 너무 빠르게 변하면 발산 위험 |

---

## 7. 함정 (Pitfalls) — 자주 틀리는 지점

### 함정 1: Actor와 Critic의 학습률을 같게 설정
Actor는 방향 탐색, Critic은 가치 추정 역할로 다릅니다. 일반적으로 Critic을 더 빠르게 ($\alpha_\phi > \alpha_\theta$) 학습시켜야 Actor가 좋은 신호를 받습니다.

### 함정 2: TD 오차 = 어드밴티지라고 무조건 동일시
정확히는 1-step TD 오차 $\delta_t$가 1-step 어드밴티지의 추정량입니다. $V_\phi$가 완벽하다면 등식이 성립하지만, 학습 초기에 $V_\phi$가 틀릴수록 편향이 생깁니다. GAE는 이 편향을 $\lambda$로 보완합니다.

### 함정 3: Critic 손실의 부호
Critic은 $V_\phi(s_t)$를 TD 타겟 $\hat{y}_t$에 가깝게 만들어야 합니다. 손실을 $(V_\phi - \hat{y})^2$로 **최소화**해야 합니다 (경사 하강). Actor는 $J(\theta)$를 **최대화** (경사 상승). 부호 혼동에 주의.

### 함정 4: "Group"의 의미 혼동 (GRPO 연계 중요)
Actor-Critic에서 "그룹"은 없습니다. GRPO에서의 그룹(같은 프롬프트에 대한 여러 응답)과 swarm에서의 그룹(에이전트 집합)은 완전히 다른 개념. Actor-Critic은 단일 에이전트 알고리즘입니다.

### 함정 5: 엔트로피 항 없이 학습
엔트로피 정규화 없이 Actor-Critic을 학습하면 정책이 조기에 수렴(premature convergence)해 탐색이 멈춥니다. A2C/PPO/SAC 모두 엔트로피 항을 씁니다.

---

## 8. GRPO와의 관계 정리

```
REINFORCE
    │ (분산 너무 큼)
    ↓
Actor-Critic (TD + 별도 Critic)
    │ (Critic 네트워크 비용 큼)
    ↓
PPO (클리핑으로 안정화 + GAE)
    │ (LLM에서 Critic = 거대 모델 → 메모리 2배)
    ↓
GRPO (Critic 제거 → 그룹 통계로 어드밴티지 추정)
```

| 알고리즘 | Baseline 계산 방법 | Critic 필요 |
|---------|-------------------|------------|
| REINFORCE | 없음 (또는 상수) | 없음 |
| Actor-Critic | 별도 $V_\phi$ 네트워크 | 있음 |
| PPO | GAE + 별도 $V_\phi$ | 있음 |
| **GRPO** | **그룹 보상 평균** | **없음** |

**GRPO의 어드밴티지 추정**:

$$\hat{A}_{i} = \frac{r_i - \mu_{\text{group}}}{\sigma_{\text{group}}}$$

여기서 $\mu_{\text{group}}$과 $\sigma_{\text{group}}$은 같은 질문에 대한 그룹 내 보상들의 평균과 표준편차. Critic 네트워크 없이 그룹 통계만으로 "평균 대비 얼마나 좋은가"를 계산합니다.

---

## 9. 다음 단계

이 노트를 소화했다면 자연스럽게 이어지는 주제들:

| 주제 | 연결 개념 | 관련 파일 |
|------|-----------|-----------|
| **GRPO 직관** | Actor-Critic → PPO → GRPO 계보 | `grpo-intuition.md` |
| **PPO 수식** | GAE, 클리핑, KL 제약 | — |
| **Multi-agent AC** | 여러 Actor + 중앙 Critic (CTDE) | — |
| **M²GRPO 분석** | GRPO를 swarm에 적용 | `m2grpo-paper-deep-dive.md` |
| **학습 경로 전체** | Stage 0~6 의존 그래프 | `grpo-swarm-learning-path.md` |

> 특히 swarm RL로 이어지려면: 단일 에이전트 Actor-Critic → **중앙화 훈련 분산화 실행 (CTDE / Centralized Training Decentralized Execution)** → Multi-agent Actor-Critic (MADDPG, MAPPO) → GRPO 멀티에이전트 확장 순서를 추천합니다.

---

*작성일: 2026-04-30 | 출처: 교과서 수준 공개 지식 (Sutton & Barto 2018, Mnih et al. 2016, Schulman et al. 2016, 2018) | 미검증 클레임 없음*
