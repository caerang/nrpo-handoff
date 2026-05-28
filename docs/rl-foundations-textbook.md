# RL 기초 종합 리뷰 — GRPO를 위한 자습 소책자

> 이 책자는 `grpo-intuition.md`의 §0 "5분 RL 미니 복습"을 자습 가능한 형식으로 풀어 쓴 자료다. 학부에서 선형대수·미적분·이산수학·공업수학을 들었으나 시간이 지나 기억이 흐릿한 재학습자(re-learner)를 위한 강의 자료.

---

## 머리말

### 누구를 위한 책자인가

- 학부 시절 수학 기초를 갖췄으나 20여 년 지나 기억이 희미한 분
- GRPO를 swarm formation/control에 응용하기 위해 RL 기초를 다시 다지고 싶은 분
- 짧은 요약이 아니라 **혼자서 천천히 따라가며 이해**할 수 있는 형식을 원하는 분

### 어떻게 읽으면 좋은가

- 처음부터 순서대로 읽기. 각 장은 앞 장에 의존.
- 수식을 만나면 그냥 통과하지 말고, 각 기호의 의미를 한 번씩 입으로 말해보기.
- "직관" 단락은 수식 직전에 읽고, "재직관화" 단락은 수식 직후에 읽기 — 이 순서가 중요.
- 막히면 부록 A (학부 수학 복습)로 돌아가기.
- 한 장이 끝날 때마다 "다음 장과의 연결" 단락을 의식적으로 읽기 — 개념의 다리.

### 표기 규칙

- 영어 용어를 처음 만날 때는 영-한 병기: "**Markov decision process / 마르코프 결정 과정**".
- 이후에는 본문 흐름에 맞는 한쪽만 사용.
- 수식은 LaTeX. `$...$`는 인라인, `$$...$$`는 디스플레이.
- 약어는 풀어쓰기 + 약어 병기 후 사용 (예: "Markov Decision Process (MDP)").

### 목차

- 0장. 사전 준비물 — 수학 도구 점검표
- 1장. Markov Decision Process (MDP)
- 2장. Policy, Trajectory, Value
- 3장. Policy Gradient
- 4장. Advantage Function & Actor-Critic
- 5장. PPO (Proximal Policy Optimization)
- 6장. PPO에서 GRPO로 — 다리 놓기
- 부록 A. 학부 수학 빠른 복습
- 부록 B. 다음 단계

---

## 0장. 사전 준비물 — 수학 도구 점검표

이 책자에서 사용하는 학부 수학 도구는 다섯 가지다. 각 항목 옆에 "✓"를 칠 수 있으면 본문으로 넘어가도 좋다.

| 도구 | 어디에 쓰이나 |
|------|--------------|
| 벡터·행렬·내적 (linear algebra basics) | 정책 파라미터 $\theta \in \mathbb{R}^d$를 다루기 위해 |
| Gradient $\nabla_\theta f$ | 목적함수를 최대화/최소화하기 위해 |
| Chain rule (연쇄 법칙) | 합성 함수 미분 — 신경망 backprop의 본질 |
| 기댓값 $\mathbb{E}[\cdot]$ | RL 목적함수가 그 자체로 기댓값 |
| Log-derivative trick (로그-미분 항등식) | Policy gradient의 핵심 트릭 |

각 도구의 정확한 정의는 부록 A에 정리되어 있다. 본문에서 도구를 처음 사용하는 시점에 한 줄 복기를 곁들이겠다.

---

## 1장. Markov Decision Process (MDP)

### 1.1 동기 — 왜 "Markov"인가

세상의 많은 문제는 **순차적 의사결정 (sequential decision-making)** 문제다. 지금 어떤 행동을 해야 미래의 보상이 가장 클지 결정해야 한다.

문제는 미래가 지금의 결정뿐 아니라 모든 과거 history에 의존할 수 있다는 점이다. 만약 그렇다면 history가 길어질수록 상태공간이 폭발해 다루기 불가능해진다.

여기서 **마르코프 가정 (Markov assumption)**이 등장한다.

> "다음 상태는 오직 **현재 상태**와 **현재 행동**에만 의존한다. 과거 history는 무관하다."

이 가정은 강력한 단순화이지만, **상태(state)에 충분한 정보를 담는다면** 일반성을 잃지 않는다. 즉 "마르코프 가정"이 결국은 "상태를 어떻게 정의할 것인가"의 문제로 귀착된다.

**일상 비유**: 체스를 둘 때 다음 수를 결정하려면 무엇이 필요할까? 현재 보드 배치 + (캐슬링·앙파상 가능 여부). 어떤 순서로 그 배치에 도달했는지는 다음 수에 영향을 주지 않는다. 즉 "현재 보드 + 보조 정보"가 마르코프 상태다.

### 1.2 형식 정의

**Markov Decision Process (MDP) / 마르코프 결정 과정**은 5-튜플:

$$\mathcal{M} = (S, A, P, R, \gamma)$$

각 구성 요소:

- $S$: **상태 공간 (state space)**. 유한 (예: 격자 위치) 또는 연속 (예: 로봇의 위치·속도).
- $A$: **행동 공간 (action space)**. 유한 (예: 4방향 이동) 또는 연속 (예: 토크 값).
- $P: S \times A \to \Delta(S)$: **전이 확률 (transition probability)**. $P(s' \mid s, a)$는 상태 $s$에서 행동 $a$를 했을 때 다음 상태가 $s'$일 확률. 여기서 $\Delta(S)$는 $S$ 위 확률분포의 집합.
- $R: S \times A \to \mathbb{R}$: **보상 함수 (reward function)**. $R(s, a)$는 상태 $s$에서 행동 $a$를 했을 때 받는 즉시 보상. 확률적일 수도 있다 ($R: S \times A \to \Delta(\mathbb{R})$).
- $\gamma \in [0, 1)$: **할인계수 (discount factor)**. 미래 보상의 현재 가치를 낮춘다.

### 1.3 마르코프 성질의 형식 표현

**Markov property / 마르코프 성질**:

$$P(s_{t+1} \mid s_t, a_t, s_{t-1}, a_{t-1}, \dots, s_0, a_0) = P(s_{t+1} \mid s_t, a_t)$$

이 등식이 말하는 것: 미래 ($s_{t+1}$)의 분포는 모든 과거를 알았을 때, **사실상 현재 ($s_t, a_t$)만으로 결정된다.** 과거를 더 많이 알아도 추가 정보가 없다.

### 1.4 예시 1 — Grid World

3×3 격자에서 로봇이 출발점 $(0,0)$에서 목표 $(2,2)$로 가는 문제.

- $S = \{(i,j) : 0 \leq i,j \leq 2\}$, $|S| = 9$
- $A = \{\uparrow, \downarrow, \leftarrow, \rightarrow\}$, $|A| = 4$
- $P$: 결정적 (deterministic)으로 두면 $\uparrow$ 했으면 100% 위로. 확률적이라면 80% 의도대로, 나머지 20%는 다른 방향으로 미끄러지는 식.
- $R$: 목표 도달 시 $+1$, 그 외 $0$. 또는 매 스텝 $-0.01$ (빠른 도달 인센티브).
- $\gamma = 0.9$ 정도.

이 작은 MDP에서도 다음 장의 모든 개념(정책, 가치함수, Bellman 방정식, policy gradient)이 그대로 작동한다. 처음 배울 때 이 예제로 손계산해 보면 직관이 단단해진다.

### 1.5 예시 2 — LLM 토큰 생성

LLM에 강화학습을 적용할 때 MDP 정의:

- $S$ = "지금까지 생성된 토큰 시퀀스" — context window의 내용.
- $A$ = "다음에 생성할 토큰" — 보통 vocabulary 크기 $|A| \approx 30{,}000\text{-}100{,}000$.
- $P$: deterministic — 토큰을 추가하면 다음 상태(시퀀스)는 확정. (사실상 transition은 단순 concatenation.)
- $R$: 보통 episode 끝에 한 번 (sparse reward). 정답 여부, reward model 점수, 정답 코드 컴파일 성공 여부 등.
- $\gamma$: 1에 가까운 값 또는 1.

### 1.6 부분 관측 — POMDP

실제 swarm 로봇처럼 각 에이전트가 전역 상태를 못 보는 경우, 모델이 **Partially Observable MDP (POMDP)**가 된다.

$$\mathcal{M}_{\text{PO}} = (S, A, P, R, \Omega, O, \gamma)$$

추가된 두 요소:

- $\Omega$: **관측 공간 (observation space)**.
- $O: S \times A \to \Delta(\Omega)$: **관측 확률**. 상태 $s$이고 행동 $a$일 때 관측 $o \in \Omega$가 나타날 확률.

에이전트는 $s$를 직접 못 보고 $o$만 본다. POMDP는 본질적으로 더 어렵다 — 최적 정책이 history (또는 belief state) 전체에 의존할 수 있기 때문. 본문에서는 MDP에 집중하지만, swarm 응용 시 POMDP라는 점을 기억해두자.

### 1.7 함정과 흔한 오해

**오해 1: "마르코프 가정은 비현실적이다"**
→ 사실 거의 항상 만족 가능하다. 단지 **상태를 충분히 풍부하게 정의**하면 된다. 예: 단일 토큰만 보면 마르코프가 깨지지만 "전체 시퀀스"를 상태로 잡으면 자연스럽게 마르코프.

**오해 2: "$\gamma=1$로 두면 더 정확하다"**
→ $\gamma=1$이면 무한 episode에서 합이 발산할 위험. 또 episode가 길수록 분산이 폭증. $\gamma < 1$은 (i) 수학적 안정성과 (ii) "가까운 보상이 더 가치 있다"는 직관 둘 다 준다.

**오해 3: "보상은 그냥 task의 성공/실패를 주면 된다"**
→ Sparse reward는 학습이 매우 어렵다. 잘못 설계된 보상은 **reward hacking** (의도하지 않은 행동으로 보상만 챙기는 현상)을 낳는다. 보상 설계는 RL 응용의 가장 어려운 부분 중 하나.

### 1.8 다음 장과의 연결

MDP는 "환경"과 "보상"의 정의일 뿐이다. 실제 의사결정의 주체 — **정책 (policy)** — 은 다음 장에서 다룬다. 그리고 정책의 "좋고 나쁨"을 평가하는 도구로 **가치 함수 (value function)**가 등장한다.

---

## 2장. Policy, Trajectory, Value

### 2.1 정책 (Policy)

**Policy / 정책** $\pi$는 상태에서 행동으로의 매핑. 두 종류:

- **결정적 정책 (deterministic policy)**: $\pi: S \to A$. 즉 $a = \pi(s)$.
- **확률적 정책 (stochastic policy)**: $\pi: S \to \Delta(A)$. 즉 $a \sim \pi(\cdot \mid s)$.

본 책자에서는 확률적 정책을 기본으로 한다. 이유:

1. **탐색 (exploration)**: 결정적 정책은 학습 초기에 잘못된 행동을 반복할 수 있다. 확률적이면 자연스럽게 다양한 행동 시도.
2. **미분 가능성 (differentiability)**: $\arg\max$는 미분 불가. 확률적 정책 (예: softmax)이면 정책 자체가 $\theta$에 대해 매끄럽게 미분 가능 → policy gradient 가능.

**파라미터화된 정책 (parameterized policy)** $\pi_\theta$: $\theta \in \mathbb{R}^d$가 정책의 파라미터. 보통 신경망의 가중치. 본 책자의 모든 학습 알고리즘은 $\theta$를 조정하는 절차다.

### 2.2 Trajectory와 그 분포

**Trajectory / 궤적** $\tau$는 정책 $\pi$ 하에서 MDP를 굴렸을 때 생기는 sequence:

$$\tau = (s_0, a_0, r_0, s_1, a_1, r_1, \dots, s_{T-1}, a_{T-1}, r_{T-1}, s_T)$$

여기서 $T$는 episode 길이 (terminal 도달 시점, 또는 cutoff).

**Trajectory 분포 (trajectory distribution)** $p_\pi(\tau)$:

$$p_\pi(\tau) = p_0(s_0) \prod_{t=0}^{T-1} \pi(a_t \mid s_t) \cdot P(s_{t+1} \mid s_t, a_t)$$

각 인자의 의미:

- $p_0(s_0)$: **초기 상태 분포 (initial state distribution)**.
- $\pi(a_t \mid s_t)$: 정책이 행동을 뽑을 확률.
- $P(s_{t+1} \mid s_t, a_t)$: 환경의 전이 확률.

**연쇄 법칙으로 분해된 결합확률**: 마르코프 성질 덕분에 trajectory 전체의 확률을 단계별 확률의 곱으로 풀 수 있다. 이 분해가 §3에서 policy gradient를 유도할 때 결정적이다.

### 2.3 Return (수익)

**Return / 수익**은 한 trajectory의 누적 (할인) 보상:

$$R(\tau) = \sum_{t=0}^{T-1} \gamma^t r_t$$

여기서 $r_t = R(s_t, a_t)$.

### 2.4 강화학습의 목표

**RL의 목표 함수**: 정책에 대한 기대 수익 (expected return)을 최대화.

$$J(\pi) = \mathbb{E}_{\tau \sim p_\pi}[R(\tau)] = \mathbb{E}_{\tau \sim p_\pi}\!\left[\sum_{t=0}^{T-1} \gamma^t r_t\right]$$

이건 **trajectory에 대한 기댓값**이다. 정책 $\pi$가 trajectory 분포 $p_\pi$를 결정하고, 그 분포에서 뽑힌 trajectory의 return의 기댓값이 곧 정책의 점수.

파라미터화된 정책의 경우 $J(\theta) := J(\pi_\theta)$로 쓰고, 학습 목표는:

$$\theta^* = \arg\max_{\theta \in \mathbb{R}^d} J(\theta)$$

이걸 어떻게 풀까? 두 가지 큰 길:

1. **가치 기반 (value-based)**: $V$나 $Q$를 먼저 추정한 뒤 그로부터 정책을 추출 (Q-learning, DQN 등).
2. **정책 기반 (policy-based)**: $J(\theta)$를 $\theta$에 대해 직접 미분해서 gradient ascent (REINFORCE, PPO, GRPO 등).

본 책자는 **2번 길**을 깊게 다룬다 (GRPO가 그 길의 변종이므로).

### 2.5 가치 함수 (Value Function)

가끔 trajectory 단위가 아니라 **상태/상태-행동 단위**로 가치를 평가하고 싶다. 그래서 두 가지 가치 함수를 정의한다.

**State value function / 상태 가치 함수** ($V$, "V-함수"):

$$V^\pi(s) = \mathbb{E}_{\tau \sim p_\pi}\!\left[\left.\sum_{t=0}^{\infty} \gamma^t r_t \,\right|\, s_0 = s\right]$$

해석: "**상태 $s$에서 시작해** 정책 $\pi$를 따랐을 때 기대 수익."

**State-action value function / Q-함수**:

$$Q^\pi(s, a) = \mathbb{E}_{\tau \sim p_\pi}\!\left[\left.\sum_{t=0}^{\infty} \gamma^t r_t \,\right|\, s_0 = s,\, a_0 = a\right]$$

해석: "**상태 $s$에서 행동 $a$를 한 번 한 뒤** 정책 $\pi$를 따랐을 때 기대 수익."

둘 사이의 관계 (정의에서 직접):

$$V^\pi(s) = \mathbb{E}_{a \sim \pi(\cdot \mid s)}[Q^\pi(s, a)]$$

즉 V는 Q를 정책에 따라 평균한 값.

### 2.6 Bellman 방정식

가치 함수는 **재귀적 구조**를 가진다 — 한 시점의 가치는 즉시 보상 + 다음 시점의 가치로 풀어낼 수 있다.

**Bellman expectation equation (V-form)**:

$$V^\pi(s) = \mathbb{E}_{a \sim \pi(\cdot \mid s)}\!\left[ R(s, a) + \gamma\, \mathbb{E}_{s' \sim P(\cdot \mid s, a)}[V^\pi(s')] \right]$$

**Q-form**:

$$Q^\pi(s, a) = R(s, a) + \gamma\, \mathbb{E}_{s' \sim P(\cdot \mid s, a)}\!\left[\mathbb{E}_{a' \sim \pi(\cdot \mid s')}[Q^\pi(s', a')]\right]$$

#### 유도 스케치 (V-form)

정의에서:

$$V^\pi(s) = \mathbb{E}\!\left[r_0 + \gamma r_1 + \gamma^2 r_2 + \cdots \,\Big|\, s_0 = s\right]$$

첫 항 $r_0$를 분리:

$$V^\pi(s) = \mathbb{E}[r_0 \mid s_0=s] + \gamma\, \mathbb{E}\!\left[r_1 + \gamma r_2 + \cdots \,\Big|\, s_0 = s\right]$$

첫 항: $\mathbb{E}[r_0 \mid s_0 = s] = \mathbb{E}_{a \sim \pi(\cdot|s)}[R(s,a)]$.

둘째 항: tower property로 $s_1$에 대한 조건부 기댓값을 안쪽에 끼워넣는다.

$$\mathbb{E}\!\left[r_1 + \gamma r_2 + \cdots \,\Big|\, s_0 = s\right] = \mathbb{E}_{a \sim \pi(\cdot|s),\, s' \sim P(\cdot|s,a)}\!\left[\mathbb{E}\!\left[r_1 + \gamma r_2 + \cdots \,\Big|\, s_1 = s'\right]\right]$$

마르코프 성질로 인해 $\mathbb{E}[r_1 + \gamma r_2 + \cdots \mid s_1 = s']$의 정의가 사실 $V^\pi(s')$다 (시점 이동 외에는 같은 형태).

따라서:

$$V^\pi(s) = \mathbb{E}_{a \sim \pi}[R(s,a)] + \gamma\, \mathbb{E}_{a \sim \pi,\, s' \sim P}[V^\pi(s')]$$

이걸 묶으면 Bellman expectation equation의 V-form이 된다.

**왜 중요한가**: Bellman 방정식이 $V$에 대한 **fixed-point equation**이라는 점. 즉 어떤 연산자 $T^\pi$를 정의하면 $V^\pi = T^\pi V^\pi$. $T^\pi$가 contraction이므로 (Banach 고정점 정리) 임의의 $V_0$에서 시작해 $V_{k+1} = T^\pi V_k$를 반복하면 $V^\pi$로 수렴한다 — **value iteration**의 토대.

### 2.7 최적 정책

**Bellman optimality equation**:

$$V^*(s) = \max_a \left\{ R(s, a) + \gamma\, \mathbb{E}_{s' \sim P}[V^*(s')] \right\}$$

**최적 Q-함수**:

$$Q^*(s, a) = R(s, a) + \gamma\, \mathbb{E}_{s' \sim P}\!\left[\max_{a'} Q^*(s', a')\right]$$

**최적 정책 (보통 deterministic)**:

$$\pi^*(s) = \arg\max_a Q^*(s, a)$$

이 식이 가치 기반 RL의 출발점 — Q-learning은 $Q^*$를 직접 추정하려는 접근.

### 2.8 다음 장과의 연결

목적함수 $J(\theta)$를 정했고, 가치 함수 $V, Q$를 정의했다. 이제 $J(\theta)$를 $\theta$로 직접 미분하는 방법을 배운다 — **policy gradient**. 이 미분이 가능하다는 게 정책 기반 RL의 모든 것이다.

---

## 3장. Policy Gradient

### 3.1 동기 — 왜 정책을 직접 미분하는가

이 장의 목표를 한 줄로: **목적함수 $J(\theta) = \mathbb{E}_\tau[R(\tau)]$를 파라미터 $\theta$에 대해 직접 미분해서 gradient ascent로 최적화하는 방법**을 익힌다.

#### 두 가지 길을 다시 비교

§2.4에서 RL을 푸는 두 큰 길을 소개했다.

**가치 기반 (value-based)**: $Q^*$를 추정한 뒤 $\arg\max_a Q^*$로 정책을 추출. Q-learning, DQN이 대표.

이 길의 단점:

1. **연속 행동공간에서 막힌다.** 행동이 $a \in \mathbb{R}^k$ (예: 로봇 토크 명령 같은 실수 벡터)면 $\arg\max$를 취하기가 비싸거나 불가능. 매 step에 어떤 토크 값이 최선인지 무한 탐색해야 한다.
2. **정책이 결정적이라 별도 탐색 트릭이 필요.** $\arg\max$의 결과는 항상 같은 행동. 학습 초기에 잘못된 행동을 무한 반복할 위험. 그래서 $\epsilon$-greedy 같은 트릭으로 인위적 무작위성 주입.
3. **자연스러운 정책 표현을 무시.** LLM은 본질적으로 토큰 위 확률분포를 출력. 그걸 굳이 Q-함수로 우회할 이유가 없다.

**정책 기반 (policy-based)**: 정책 $\pi_\theta$를 직접 파라미터화하고 $J(\theta)$를 직접 최대화. 위 단점들이 자연스럽게 해소된다. REINFORCE → A2C → TRPO → PPO → GRPO가 모두 이 길의 변종.

요약: **GRPO를 이해하려면 policy gradient의 기초가 단단해야 한다.** 이 장이 그 기초를 깐다.

#### 한 가지 큰 도전을 직시하자

목적함수를 다시 쓰면:

$$J(\theta) = \mathbb{E}_{\tau \sim p_{\pi_\theta}}[R(\tau)]$$

여기서 어색한 점이 하나 있다. **trajectory의 분포 $p_{\pi_\theta}$ 자체가 $\theta$에 의존한다**. 정책이 $\theta$의 함수이고, 정책이 trajectory를 결정하니까. 즉:

> "$\theta$가 조금 바뀌면, 어떤 trajectory가 자주 나오는지 자체가 바뀐다. 그러면 그 평균($J$)도 바뀐다. 이 변화율을 어떻게 잡을까?"

단순히 $R(\tau)$를 미분할 수는 없다 — $R$은 $\theta$와 무관 (보상 함수는 환경 소속). 결국 분포의 변화를 잡아야 한다. 그 도구가 다음 절의 **log-derivative trick**이다.

### 3.2 Log-derivative trick — Policy gradient의 모든 것을 떠받치는 한 줄

#### 항등식의 본 모습

미분 가능한 분포 $p_\theta(x)$에 대해 다음이 성립한다.

$$\boxed{\nabla_\theta p_\theta(x) = p_\theta(x) \cdot \nabla_\theta \log p_\theta(x)}$$

**좌변·우변 풀이**:
- 좌변 $\nabla_\theta p_\theta(x)$: 분포의 확률밀도값 자체를 $\theta$에 대해 미분한 것. 한 점 $x$에서 "$\theta$가 조금 바뀌면 그 점의 밀도가 어떻게 변하는가."
- 우변 $p_\theta(x) \cdot \nabla_\theta \log p_\theta(x)$: 같은 양을 두 조각의 곱으로 본다. 첫 조각 $p_\theta(x)$는 그 점의 밀도 자체. 둘째 조각 $\nabla_\theta \log p_\theta(x)$는 **로그-밀도의 gradient** — "log scale에서 $\theta$가 변할 때 그 점의 (log) 밀도가 어느 방향으로 움직이는가."

**왜 같은가** — 한 줄 유도. 로그의 미분에서 시작:

$$\nabla_\theta \log p_\theta(x) = \frac{1}{p_\theta(x)} \cdot \nabla_\theta p_\theta(x)$$

(고등학교 미적분의 $\frac{d}{dx}\log f(x) = f'(x)/f(x)$과 같은 형태. `rl-math-prelude-textbook.md` §6.4의 유도 그대로.)

양변에 $p_\theta(x)$를 곱하면 박스 식이 된다.

#### 상세 유도 — 단계별 분해

"한 줄 유도"는 개요이다. 각 단계가 실제로 어떻게 분해되는지 천천히 풀어보자. $\theta \in \mathbb{R}^d$ 일반적인 벡터 파라미터로 유도한다.

---

**사전 가정 (필수 확인)**

이 트릭이 적법하게 쓰이려면 두 조건이 필요하다.

- **조건 1**: $p_\theta(x)$가 $\theta$에 대해 **미분 가능 (differentiable)**하다.
- **조건 2**: 다루는 $x$ 범위에서 $p_\theta(x) > 0$이다. ($p_\theta(x) = 0$이면 $\log 0 = -\infty$로 발산해 트릭 적용 불가.)

연속 확률분포는 support 위에서 보통 조건 2를 만족한다. Gaussian은 모든 $x \in \mathbb{R}$에서 밀도 $> 0$이므로 두 조건 모두 충족.

---

**Step 1 — 합성 함수로 분해하기 (Chain Rule 준비)**

$\log p_\theta(x)$를 두 함수의 합성으로 본다.

$$h(\theta) = \log p_\theta(x) = g(u(\theta))$$

- **내부 함수**: $u(\theta) = p_\theta(x)$ — $x$를 고정했을 때, $\theta$만의 함수
- **외부 함수**: $g(u) = \log u$ — $u > 0$에서 정의

"$\theta$를 바꾼다 → $p_\theta(x)$ 값이 바뀐다 → 그 로그가 바뀐다" 라는 인과 사슬을 두 단계로 명시한 것이다.

---

**Step 2 — Chain Rule 적용 (각 성분 $\theta_k$에 대해)**

$\theta \in \mathbb{R}^d$의 $k$번째 성분 $\theta_k$에 대한 편미분:

$$\frac{\partial}{\partial \theta_k} \log p_\theta(x) = \frac{\partial g}{\partial u}\bigg|_{u = p_\theta(x)} \cdot \frac{\partial u}{\partial \theta_k}$$

각 인자를 따로 계산한다.

**외부 함수 미분** $\left(g(u) = \log u\right)$:

$$\frac{d g}{d u} = \frac{d}{du} \log u = \frac{1}{u}$$

$u = p_\theta(x)$를 대입:

$$\frac{\partial g}{\partial u}\bigg|_{u = p_\theta(x)} = \frac{1}{p_\theta(x)}$$

**내부 함수 미분** $\left(u(\theta) = p_\theta(x)\right)$:

$$\frac{\partial u}{\partial \theta_k} = \frac{\partial p_\theta(x)}{\partial \theta_k}$$

"$\theta_k$가 아주 조금 바뀔 때, 점 $x$에서의 확률밀도값이 얼마나 바뀌는가." 신경망 파라미터라면 backprop으로 계산된다.

**둘을 합치면:**

$$\frac{\partial}{\partial \theta_k} \log p_\theta(x) = \frac{1}{p_\theta(x)} \cdot \frac{\partial p_\theta(x)}{\partial \theta_k}$$

---

**Step 3 — 모든 성분을 gradient 벡터로 묶기**

위 편미분 등식이 $k = 1, \dots, d$ 전체에 동시에 성립하므로 열 벡터로 쌓으면:

$$\begin{pmatrix} \dfrac{\partial \log p_\theta(x)}{\partial \theta_1} \\[6pt] \vdots \\[2pt] \dfrac{\partial \log p_\theta(x)}{\partial \theta_d} \end{pmatrix} = \frac{1}{p_\theta(x)} \begin{pmatrix} \dfrac{\partial p_\theta(x)}{\partial \theta_1} \\[6pt] \vdots \\[2pt] \dfrac{\partial p_\theta(x)}{\partial \theta_d} \end{pmatrix}$$

gradient 기호로 압축:

$$\nabla_\theta \log p_\theta(x) = \frac{1}{p_\theta(x)} \cdot \nabla_\theta p_\theta(x)$$

---

**Step 4 — 양변에 $p_\theta(x)$를 곱해 박스 식 완성**

조건 2에 의해 $p_\theta(x) > 0$이므로 양변에 곱해도 부호나 방향이 뒤집히지 않는다:

$$\boxed{\nabla_\theta p_\theta(x) = p_\theta(x) \cdot \nabla_\theta \log p_\theta(x)} \quad \checkmark$$

---

**구체 예 — Gaussian 분포로 확인**

추상적 유도를 가장 흔히 쓰이는 분포로 검증해보자. 평균 파라미터 $\mu$ (스칼라), 고정 분산 $\sigma^2$인 1차원 Gaussian:

$$p_\mu(x) = \frac{1}{\sqrt{2\pi}\,\sigma} \exp\!\left(-\frac{(x-\mu)^2}{2\sigma^2}\right)$$

**방법 A — $p_\mu(x)$를 $\mu$에 대해 직접 미분:**

지수 부분에 Chain Rule 적용 ($e^{f(\mu)}$의 미분은 $f'(\mu)\cdot e^{f(\mu)}$):

$$\frac{d}{d\mu} p_\mu(x) = \frac{1}{\sqrt{2\pi}\,\sigma} \cdot \exp\!\left(-\frac{(x-\mu)^2}{2\sigma^2}\right) \cdot \frac{d}{d\mu}\!\left[-\frac{(x-\mu)^2}{2\sigma^2}\right]$$

$$= p_\mu(x) \cdot \frac{x - \mu}{\sigma^2}$$

**방법 B — log-derivative 경로 ($\log p_\mu(x)$를 먼저 구한 뒤 미분):**

$$\log p_\mu(x) = \underbrace{-\log(\sqrt{2\pi}\,\sigma)}_{\mu\text{에 무관, 미분 시 }0} - \frac{(x-\mu)^2}{2\sigma^2}$$

$$\frac{d}{d\mu} \log p_\mu(x) = \frac{d}{d\mu}\!\left[-\frac{(x-\mu)^2}{2\sigma^2}\right] = \frac{x - \mu}{\sigma^2}$$

박스 식 적용:

$$\frac{d}{d\mu} p_\mu(x) = p_\mu(x) \cdot \underbrace{\frac{x-\mu}{\sigma^2}}_{\displaystyle\frac{d}{d\mu}\log p_\mu(x)} \quad \checkmark$$

두 방법이 같은 결과를 준다. **방법 B가 실전에서 유리한 이유**: 지수 함수에서 $\log$를 취하면 $\exp$이 사라져 계산이 단순해진다. 로그를 먼저 취하는 것이 log-derivative trick의 핵심 이득이다.

**수치로도 검증 ($\mu=0$, $\sigma=1$, $x=1$)**:

$$p_0(1) = \frac{1}{\sqrt{2\pi}} e^{-1/2} \approx 0.2420$$

$$\frac{d}{d\mu} p_\mu(1)\bigg|_{\mu=0} = 0.2420 \cdot \frac{1 - 0}{1} = 0.2420$$

유한 차분 (forward difference) 확인: $\dfrac{p_{0.001}(1) - p_0(1)}{0.001} \approx 0.2420$ — 수치적으로도 일치.

**이 예가 swarm RL과 직접 연결되는 이유**: 연속 행동 공간의 정책을 $\pi_\theta(\cdot|s) = \mathcal{N}(\mu_\theta(s),\, \sigma^2)$로 두는 것이 swarm/robot RL의 표준이다. 이 경우:

$$\log \pi_\theta(a | s) = \text{const} - \frac{(a - \mu_\theta(s))^2}{2\sigma^2}$$

log-derivative는 그 자리에서 바로 계산 가능하고 — 위 예제의 $\frac{x-\mu}{\sigma^2}$ 패턴이 신경망 $\mu_\theta(s)$에 대한 backprop으로 이어진다.

---

#### 왜 이게 결정적인가 — 기댓값에 적용

분포 $p_\theta$ 하의 어떤 함수 $f(x)$의 기댓값을 $\theta$로 미분해보자.

**Step (i)** — 정의 그대로 펼치기:

$$\nabla_\theta \mathbb{E}_{x \sim p_\theta}[f(x)] = \nabla_\theta \int p_\theta(x) f(x)\, dx$$

좌변은 "분포 $p_\theta$ 하 $f$의 평균"의 gradient. 우변은 그 평균의 적분 표현.

**Step (ii)** — 미분과 적분 순서를 바꾸자 (Leibniz 규칙). $f(x)$는 $\theta$에 무관 (그저 점수)이므로 $f$는 그대로 두고 $p_\theta$만 미분된다:

$$= \int \nabla_\theta p_\theta(x) \cdot f(x)\, dx$$

**Step (iii)** — 박스 항등식 적용:

$$= \int p_\theta(x) \cdot \nabla_\theta \log p_\theta(x) \cdot f(x)\, dx$$

**Step (iv)** — 다시 기댓값으로 묶음:

$$\boxed{\nabla_\theta \mathbb{E}_{x \sim p_\theta}[f(x)] = \mathbb{E}_{x \sim p_\theta}\!\left[f(x) \cdot \nabla_\theta \log p_\theta(x)\right]}$$

**이 식이 말하는 것**: 분포에 대한 기댓값의 gradient가 **다시 같은 분포에 대한 기댓값**으로 표현된다.

**왜 이게 결정적인가**: 우변이 다시 기댓값이라는 점이다. 즉 표본 $x_1, \dots, x_N \sim p_\theta$를 뽑아 평균내면 그게 곧 gradient의 추정이 된다 — Monte Carlo 추정이 가능. 분포 자체를 변형하지 않고도 gradient를 잡는다.

이 한 줄이 **policy gradient theorem의 모든 것**이다. 다음 절에서 이걸 RL에 그대로 꽂는다.

### 3.3 Policy Gradient Theorem — 본격 유도

목적: $\nabla_\theta J(\theta) = \nabla_\theta \mathbb{E}_{\tau \sim p_{\pi_\theta}}[R(\tau)]$를 sample로 계산 가능한 형태로 풀어쓰는 것.

#### Step 1 — Log-derivative trick 적용

§3.2의 박스 식 두 번째 형태를 분포 $p_\theta = p_{\pi_\theta}(\tau)$, 함수 $f(\tau) = R(\tau)$로 직접 적용:

$$\nabla_\theta J(\theta) = \mathbb{E}_{\tau \sim p_{\pi_\theta}}\!\left[R(\tau) \cdot \nabla_\theta \log p_{\pi_\theta}(\tau)\right]$$

**이 식이 말하는 것**: "정책으로 trajectory $\tau$를 굴려본 뒤, 그 trajectory의 return($R(\tau)$)에 그 trajectory가 나올 log-확률의 gradient($\nabla_\theta \log p_{\pi_\theta}(\tau)$)를 곱한 것의 평균이 곧 우리가 원하는 $\nabla_\theta J$."

문제는 $\log p_{\pi_\theta}(\tau)$가 추상적이라는 점. 풀어 써야 실제 계산이 된다.

#### Step 2 — Trajectory 확률을 풀어쓰기

§2.2에서 trajectory 분포를 풀었다:

$$p_{\pi_\theta}(\tau) = p_0(s_0) \prod_{t=0}^{T-1} \pi_\theta(a_t \mid s_t) \cdot P(s_{t+1} \mid s_t, a_t)$$

**각 인자의 의미와 $\theta$ 의존성**:
- $p_0(s_0)$ — episode 시작 상태의 분포. 환경의 초기조건. **$\theta$에 무관**.
- $\pi_\theta(a_t \mid s_t)$ — 정책이 그 상태에서 그 행동을 뽑을 확률. **$\theta$에 의존.**
- $P(s_{t+1} \mid s_t, a_t)$ — 환경의 전이 확률. 정책과 별개의 환경 동역학. **$\theta$에 무관**.

로그를 취하면 곱이 합이 된다 (로그의 기본 성질):

$$\log p_{\pi_\theta}(\tau) = \log p_0(s_0) + \sum_{t=0}^{T-1} \log \pi_\theta(a_t \mid s_t) + \sum_{t=0}^{T-1} \log P(s_{t+1} \mid s_t, a_t)$$

세 덩어리. 각각 (i) 초기조건, (ii) 정책의 행동 선택, (iii) 환경의 전이 — trajectory 안에서 일어나는 모든 일을 분리한 것.

#### Step 3 — $\theta$에 무관한 항은 사라진다

세 항을 $\theta$로 미분:

- $\log p_0(s_0)$: $\theta$ 무관 → $\nabla_\theta = 0$. 사라짐.
- $\sum_t \log \pi_\theta(a_t|s_t)$: $\theta$ 의존 → 살아남음.
- $\sum_t \log P(s_{t+1}|s_t, a_t)$: $\theta$ 무관 → $\nabla_\theta = 0$. 사라짐.

따라서:

$$\nabla_\theta \log p_{\pi_\theta}(\tau) = \sum_{t=0}^{T-1} \nabla_\theta \log \pi_\theta(a_t \mid s_t)$$

**이 단계가 정말 중요하다 — 왜?**: 환경 모델 $P$의 gradient가 식에서 사라졌다는 점. 즉 환경 동역학을 모르고도 ($P$의 형태를 모르고도) trajectory 샘플만으로 gradient 계산 가능. 이게 **model-free RL의 출발점**이다. RL이 시뮬레이션이나 실제 로봇처럼 "굴려보면 결과가 나오지만 내부 식은 모르는" 환경에서 작동하는 본질적 이유.

#### Step 4 — 종합: Policy Gradient Theorem

Step 1과 Step 3을 합치면:

$$\boxed{\nabla_\theta J(\theta) = \mathbb{E}_{\tau \sim p_{\pi_\theta}}\!\left[R(\tau) \cdot \sum_{t=0}^{T-1} \nabla_\theta \log \pi_\theta(a_t \mid s_t)\right]}$$

**전체 식이 말하는 것 — 한 문장으로**:
> "각 trajectory $\tau$에 대해, 그 안의 모든 행동의 log-확률 gradient를 더하고, 거기에 trajectory의 총 return을 곱한 뒤, 여러 trajectory에 대해 평균낸다."

**기호 한 번 더 천천히**:
- $R(\tau)$ — 그 한 판의 누적 보상 (스칼라). "이번 trajectory는 얼마짜리였나."
- $\nabla_\theta \log \pi_\theta(a_t|s_t)$ — 시점 $t$에서 그 (상태, 행동) 페어의 log-확률 gradient. 벡터. "이 페어의 확률을 $\theta$ 공간에서 어느 방향으로 올려야 하는지 가리키는 화살표."
- $\sum_{t=0}^{T-1}$ — 한 trajectory 안의 모든 시점 $t$에 대해 합산.
- $\mathbb{E}_{\tau \sim p_{\pi_\theta}}$ — 여러 trajectory를 굴려서 평균.

**직관**: $R(\tau)$가 양수(좋은 trajectory)면 그 trajectory의 모든 행동의 log-확률을 올리는 방향으로 $\theta$가 움직인다. 음수면 내리는 방향. **좋은 trajectory의 행동들은 더 자주 나오게, 나쁜 trajectory의 행동들은 덜 자주 나오게.**

### 3.4 Causality — 시간의 화살을 존중하기

#### 문제 — 모든 행동에 같은 가중치는 비합리적

§3.3의 식은 한 trajectory 안의 모든 시점 행동에 **같은 가중치 $R(\tau)$**를 준다. 하지만 이건 비합리적이다. 작은 예로 들여다보자.

trajectory가 다음과 같았다고 하자:
- $t=0$: 좋은 행동 → 즉시 보상 $r_0 = +10$
- $t=1$: 나쁜 행동 → 즉시 보상 $r_1 = -5$
- $t=2$: 좋은 행동 → 즉시 보상 $r_2 = +10$

$R(\tau) = 10 - 5 + 10 = +15$ (양수, 좋은 trajectory). §3.3 식대로면 가운데 "나쁜 행동"의 log-확률도 $+15$의 가중치로 올리게 된다. 명백히 잘못.

근본 원인: **시점 $t$의 행동은 시점 $t$ 이후의 보상에만 영향을 줄 수 있다.** 미래의 행동이 과거의 보상을 만들지는 않는다. 시간의 화살은 한 방향. 이걸 **causality (인과성)**라 부른다.

#### 해결 — Return-to-go

$R(\tau)$를 시점별 잔여 수익 (return-to-go) $G_t$로 대체한다.

$$G_t := \sum_{t' = t}^{T-1} \gamma^{t' - t} r_{t'}$$

**이 식이 말하는 것**: "시점 $t$부터 끝까지의 누적 (할인) 보상." 즉 **그 시점의 행동이 영향을 줄 수 있는 미래 보상만** 계산.

**기호**:
- $r_{t'}$ — 시점 $t'$의 즉시 보상.
- $\gamma^{t'-t}$ — 시점 $t$로부터 $t'-t$ 스텝 떨어진 미래 보상의 할인 계수. $t'=t$이면 $\gamma^0 = 1$, $t'=t+1$이면 $\gamma$, ...
- 합 범위 $t' = t, \dots, T-1$ — 시점 $t$부터 episode 끝까지.

위 예시로 다시 보면: $G_0 = 10 + \gamma(-5) + \gamma^2(10)$, $G_1 = -5 + \gamma(10)$, $G_2 = 10$. 가운데 나쁜 행동의 가중치 $G_1$은 자기 행동 이후의 보상만 반영 — 더 정직한 신호.

수정된 policy gradient:

$$\boxed{\nabla_\theta J(\theta) = \mathbb{E}\!\left[\sum_{t=0}^{T-1} \nabla_\theta \log \pi_\theta(a_t \mid s_t) \cdot G_t\right]}$$

**왜 이게 unbiased인가** (직관 한 줄): 시점 $t$ 이전의 보상 $r_0, \dots, r_{t-1}$은 시점 $t$의 행동과 통계적으로 무관. 그 항을 가중치에서 빼는 건 평균에 영향을 주지 않는다 (기댓값이 0인 항을 뺀 것이니까). 정확한 증명은 §3.7 baseline 증명과 본질적으로 같은 논리.

### 3.5 REINFORCE 알고리즘

위 결과를 그대로 Monte Carlo 추정으로 구현하면 **REINFORCE (Williams, 1992)**가 된다. RL의 가장 기본 알고리즘.

```
초기화: θ
for each episode:
    1. trajectory τ를 π_θ로 굴려 수집
       (s_0, a_0, r_0, s_1, a_1, r_1, ..., s_{T-1}, a_{T-1}, r_{T-1})
    2. 각 시점 t에 대해 G_t = Σ_{t'=t}^{T-1} γ^{t'-t} r_{t'} 계산
    3. gradient 추정:
       ĝ = Σ_t ∇_θ log π_θ(a_t|s_t) · G_t
    4. 업데이트:
       θ ← θ + η · ĝ
```

**각 줄의 의미를 풀어보면**:

1. **데이터 수집**: 현재 정책으로 환경과 한 episode 상호작용 → trajectory 1개 획득. 이게 "굴린다"의 의미.
2. **Return-to-go 계산**: 각 시점부터 끝까지의 잔여 수익. 실제 구현 시 뒤에서 앞으로 누적하면 효율적 ($G_{T-1} = r_{T-1}$, $G_t = r_t + \gamma G_{t+1}$).
3. **Gradient 추정**: §3.4 식의 한 번 sample 추정. trajectory 한 개에서의 $\nabla_\theta J$의 추정값.
4. **Gradient ascent**: 학습률 $\eta$만큼 추정 방향으로 이동. Maximization이라 plus 기호.

**우아하다.** 환경 모델 모름, value 함수 모름, 한 episode trajectory 한 번이면 끝. 이게 RL이 가장 단순할 때의 모습이다.

**그런데 실전에선 거의 작동하지 않는다.** 왜인지 다음 절.

### 3.6 분산 문제 — 왜 REINFORCE가 실패하는가

REINFORCE의 gradient 추정은 **unbiased** (평균적으로는 옳음)지만 **분산이 매우 크다** (개별 추정이 들쭉날쭉).

#### 왜 분산이 큰가

$G_t$가 episode마다 매우 다르기 때문이다. 세 가지 이유:

1. **Episode가 길수록 ($T$ 큼) 누적 보상 분산 폭증.** $G_t$는 여러 step의 보상의 합이고, 각 step이 확률적이라 합의 분산은 step 수에 따라 누적된다.
2. **Sparse reward 환경에서 들쭉날쭉.** 미로 탐색 같은 task는 끝에 한 번 큰 보상, 대부분 step에서 0. 그러면 $G_t$가 운에 따라 0이거나 큰 값이 된다.
3. **확률적 환경**: 같은 행동에도 환경의 우연으로 다른 결과가 나옴.

**구체 예**: 미로 task를 100번 시도해서 1번 도달 (보상 +100), 99번 실패 (보상 0). 평균은 1 정도지만 표준편차는 $\sigma \approx 10$ — 평균보다 훨씬 큰 노이즈.

#### 왜 분산이 크면 학습이 안 되는가

Gradient 추정의 노이즈가 크면 다음 문제들이 발생:

1. **작은 학습률을 써야 안정 → 학습 매우 느림**. 큰 lr로 업데이트하면 노이즈 따라 정책이 망가짐.
2. **잘못된 방향으로 update 위험**. 한 trajectory가 운 좋게 큰 $G_t$를 가지면, 그 안의 나쁜 행동까지 강화됨.
3. **수렴 자체가 불가능할 수도**. 노이즈가 너무 크면 평균 0의 random walk가 되어 $\theta$가 의미 있는 방향으로 안 움직임.

#### 해결의 단서

Policy gradient의 각 항 $\nabla_\theta \log \pi_\theta(a_t|s_t) \cdot G_t$에서 — $\nabla_\theta \log \pi_\theta$ 자체는 정해진 양 ($\theta$와 $(s_t, a_t)$만 정해지면 결정). 분산의 원천은 **가중치 $G_t$**다. 그러니 $G_t$를 그대로 쓰지 말고, 평균이 0인 무언가를 빼서 분산을 줄이자.

§3.7에서 baseline을 도입한다.

### 3.7 Baseline 도입 — 분산을 줄이는 (수학적으로) 공짜 트릭

#### 아이디어

$G_t$ 대신 $G_t - b(s_t)$를 쓴다. $b(s_t)$는 **baseline (기준선)**이며, 다음 조건만 만족하면 된다:

- $\theta$나 행동 $a_t$에 의존하지 않음
- 상태 $s_t$에는 의존 가능

**직관**: "이 상태에서 평균적으로 받는 보상 정도는 빼고, 실제 행동이 평균보다 얼마나 나았는지만 측정." 절대 점수 대신 상대 점수를 쓰는 셈.

#### 핵심 주장 — Unbiased는 깨지지 않는다

이렇게 baseline을 빼도 추정량은 여전히 unbiased. 즉:

$$\mathbb{E}\!\left[\nabla_\theta \log \pi_\theta(a|s) \cdot G_t\right] = \mathbb{E}\!\left[\nabla_\theta \log \pi_\theta(a|s) \cdot (G_t - b(s))\right]$$

이걸 보이려면 baseline 항만의 기댓값이 0임을 증명하면 된다 (선형성으로 분리되니까).

#### 증명 — 단계별로

증명할 것: $\mathbb{E}\!\left[\nabla_\theta \log \pi_\theta(a \mid s) \cdot b(s)\right] = 0$.

**Step 1** — 정의 그대로 적분으로 펼치기:

$$\mathbb{E}\!\left[\nabla_\theta \log \pi_\theta(a \mid s) \cdot b(s)\right] = \int_s p^\pi(s) \int_a \pi_\theta(a \mid s) \nabla_\theta \log \pi_\theta(a \mid s) \cdot b(s)\, da\, ds$$

**이 식 풀이**:
- 바깥 적분 $\int_s p^\pi(s) \, ds$ — 정책 하의 상태 분포에 대한 평균 ($p^\pi(s)$는 정책 따라 어떤 상태에 머물 빈도).
- 안쪽 적분 $\int_a \pi_\theta(a|s) \cdots da$ — 그 상태에서의 행동에 대한 기댓값.

내부 적분(안쪽)에 집중하자:

$$I(s) := \int_a \pi_\theta(a \mid s) \cdot \nabla_\theta \log \pi_\theta(a \mid s)\, da$$

(여기서 $b(s)$는 $a$에 무관하므로 안쪽 적분 밖으로 뺄 수 있다 — 잠시 빼두고 마지막에 곱한다.)

**Step 2** — 핵심 트릭: log-derivative의 역방향. §3.2 박스 식을 거꾸로:

$$\pi_\theta(a|s) \cdot \nabla_\theta \log \pi_\theta(a|s) = \nabla_\theta \pi_\theta(a|s)$$

따라서:

$$I(s) = \int_a \nabla_\theta \pi_\theta(a \mid s)\, da$$

**Step 3** — 미분과 적분의 순서를 바꾸자 (Leibniz 규칙, 정칙성 가정):

$$I(s) = \nabla_\theta \int_a \pi_\theta(a \mid s)\, da$$

**Step 4** — 마지막으로 **확률분포의 정규화 조건**:

$$\int_a \pi_\theta(a \mid s)\, da = 1$$

(어떤 상태에서든 행동의 확률을 다 더하면 1.)

따라서:

$$I(s) = \nabla_\theta 1 = 0$$

**Step 5** — 내부 적분이 0이면 전체 기댓값도 0:

$$\mathbb{E}[\nabla_\theta \log \pi_\theta(a|s) \cdot b(s)] = \int_s p^\pi(s) \cdot 0 \cdot b(s)\, ds = 0 \quad \blacksquare$$

#### 분산은 왜 줄어드나

추정량이 unbiased라는 건 평균이 그대로라는 것. 그러면 분산은?

분산의 기본 성질: 두 random variable $X$와 $Y$가 양의 상관 ($\text{Cov}(X,Y) > 0$)이면:

$$\text{Var}(X - Y) = \text{Var}(X) + \text{Var}(Y) - 2\text{Cov}(X,Y) < \text{Var}(X) + \text{Var}(Y)$$

여기서 $X = G_t$, $Y = b(s_t)$. **$b$가 $G_t$와 양의 상관을 가질수록 (즉 좋은 상태일 때 $b$도 큰 경향) 분산이 더 줄어든다.**

**최적 baseline은 $G_t$를 가장 잘 "예측"하는 함수**. 그게 정확히:

$$b^*(s) = \mathbb{E}[G_t \mid s_t = s] = V^\pi(s)$$

§2.5의 V-함수 정의 그대로! 우연이 아니다 — V는 처음부터 "이 상태에서의 평균 기대 수익"으로 정의되었으니, $G_t$의 가장 좋은 예측자가 된다.

#### 정리 — Advantage의 자연스러운 등장

자연스러운 baseline은 $V^\pi(s)$. 그러면:

$$G_t - V^\pi(s_t) \approx Q^\pi(s_t, a_t) - V^\pi(s_t) = A^\pi(s_t, a_t)$$

**왼쪽 근사의 의미**: $G_t$는 한 sample의 return-to-go인데, 이게 평균적으로 $Q^\pi(s_t, a_t)$를 추정한다 ($Q$의 정의가 그것). 그래서 $G_t - V^\pi(s_t) \approx Q - V = A$.

**$A^\pi$ — advantage function**: "이 상태에서 이 행동이 평균보다 얼마나 좋았나." 다음 장의 주제다.

### 3.8 다음 장과의 연결

지금까지의 체인을 한 번 정리:

policy gradient theorem (§3.3) → causality로 $G_t$ (§3.4) → REINFORCE의 단순함 (§3.5) → 분산 폭주 (§3.6) → baseline으로 줄이기 (§3.7) → 자연스러운 baseline은 $V^\pi$ → $G_t - V^\pi \approx A^\pi$.

이 체인이 modern policy gradient 알고리즘 — A2C, TRPO, PPO, GRPO 등 — 의 공통 토대다.

다음 장 (4장)은 advantage를 본격적으로 다룬다: 정확한 정의, 추정 방법(GAE — 편향과 분산의 trade-off), 그리고 actor-critic 구조 (정책 신경망 + 가치 신경망 두 개를 동시 학습하는 형태).

---

## 4장. Advantage Function & Actor-Critic

### 4.1 Advantage 정의와 의미

**Advantage function / 우위 함수**:

$$A^\pi(s, a) := Q^\pi(s, a) - V^\pi(s)$$

해석: "**상태 $s$에서 행동 $a$를 하는 것이 정책 $\pi$의 평균보다 얼마나 좋은가.**"

성질:

- $A^\pi(s, a) > 0$: 행동 $a$가 평균보다 좋음 → 그쪽으로 정책을 밀어야 함.
- $A^\pi(s, a) < 0$: 행동 $a$가 평균보다 나쁨 → 그쪽 확률을 줄여야 함.
- $\mathbb{E}_{a \sim \pi(\cdot | s)}[A^\pi(s, a)] = 0$: 정책의 평균에 대해 advantage는 0 (이건 $V$가 $Q$의 정책 평균이기 때문에 자명).

### 4.2 Advantage 기반 Policy Gradient

§3.7의 baseline $b(s) = V^\pi(s)$를 적용:

$$\nabla_\theta J(\theta) = \mathbb{E}\!\left[\sum_{t=0}^{T-1} \nabla_\theta \log \pi_\theta(a_t \mid s_t) \cdot A^\pi(s_t, a_t)\right]$$

이게 modern policy gradient의 표준 형태. 이후 모든 알고리즘 (PPO, GRPO, DPO, ...)가 이 골격에서 변형된다.

### 4.3 Advantage 추정 — 세 가지 방법

문제: $A^\pi$를 우리가 모른다. 추정해야 한다.

#### 방법 1 — Monte Carlo + V 근사

$$\hat{A}_t^{\text{MC}} = G_t - V_\phi(s_t)$$

- $G_t$: trajectory에서 직접 계산한 return-to-go.
- $V_\phi$: 별도 신경망이 학습한 $V^\pi$의 근사.

특성: **편향 작음, 분산 큼** ($G_t$의 분산이 그대로 들어감).

#### 방법 2 — TD-error (Temporal Difference)

$$\hat{A}_t^{\text{TD}} = r_t + \gamma V_\phi(s_{t+1}) - V_\phi(s_t) =: \delta_t$$

이건 Bellman expectation equation의 양변 차이 — "한 스텝 후의 추정"과 "현재 추정"의 차이.

특성: **편향 큼 ($V_\phi$가 근사이므로), 분산 작음** (Monte Carlo의 누적 분산이 없음).

#### 방법 3 — GAE (Generalized Advantage Estimation; Schulman et al. 2016)

방법 1과 2의 trade-off를 매끄럽게 잇는 추정량:

$$\hat{A}_t^{\text{GAE}(\lambda)} = \sum_{k=0}^{\infty} (\gamma \lambda)^k \delta_{t+k}$$

여기서 $\delta_t = r_t + \gamma V_\phi(s_{t+1}) - V_\phi(s_t)$ (방법 2의 TD-error).

$\lambda$의 역할:
- $\lambda = 0$: $\hat{A}_t = \delta_t$ — 순수 TD-error (편향 큼, 분산 작음).
- $\lambda = 1$: 매개변수 약간의 조작으로 Monte Carlo와 등가 (편향 작음, 분산 큼).
- 보통 $\lambda = 0.95$ 정도가 sweet spot.

### 4.4 Actor-Critic 구조

Advantage 기반 policy gradient를 실전에서 쓰려면 두 신경망이 필요하다:

- **Actor (배우)**: 정책 $\pi_\theta$. 행동을 결정.
- **Critic (비평가)**: 가치 함수 $V_\phi$. Actor의 행동을 평가 (advantage 계산).

#### Actor-Critic 학습 루프

```
초기화: θ (actor), φ (critic)
for iteration = 1, 2, ...:
    1. Actor π_θ로 trajectories 수집
    2. Critic V_φ로 GAE Â_t 계산
    3. Actor 업데이트:
       L_actor = -Σ_t log π_θ(a_t|s_t) · Â_t
       θ ← θ - η · ∇_θ L_actor
    4. Critic 업데이트 (회귀):
       L_critic = Σ_t (V_φ(s_t) - G_t)²
       φ ← φ - η · ∇_φ L_critic
```

### 4.5 함정과 실전 팁

- **Critic 학습이 actor보다 늦으면** advantage 추정이 부정확 → 학습 불안정.
- **Critic이 너무 큰 신경망**: actor와 비슷한 크기가 보통 적절. 너무 작으면 $V$를 못 따라감, 너무 크면 overfitting.
- **Advantage 정규화 (advantage normalization)**: 미니배치 advantage를 standardize ($\hat{A} \to (\hat{A} - \mu) / \sigma$) — 안정성에 매우 큰 도움. 이게 없으면 PPO/GRPO도 잘 안 된다.

### 4.6 다음 장과의 연결

Actor-critic이 잘 작동하려면 한 가지 더 필요하다 — **policy update를 너무 크게 하지 않기**. 한 step에 정책이 너무 많이 변하면 trajectory 분포가 급변해 critic 추정이 무너지고 학습이 발산. 이걸 막는 두 가지 방법이 TRPO와 PPO다. 다음 장.

---

## 5장. PPO (Proximal Policy Optimization)

### 5.1 동기 — 왜 PPO가 등장했나

REINFORCE/Vanilla policy gradient의 실용 문제: **gradient step의 크기가 부적절하면 정책이 망가진다.** 학습률 튜닝이 매우 민감.

원인: 정책이 한 step에 너무 많이 변하면 새 정책이 옛 trajectory 분포에서 매우 다른 행동을 하게 되고, 다음 iteration의 데이터 분포가 급변. 이게 발산을 일으킴.

#### 첫 시도: TRPO (Schulman et al. 2015)

**Trust Region Policy Optimization**: 정책 업데이트의 "거리"를 KL divergence로 명시적 제약.

$$\max_\theta \mathbb{E}\!\left[\frac{\pi_\theta(a \mid s)}{\pi_{\text{old}}(a \mid s)} \hat{A}_t\right]$$

$$\text{subject to: } \mathbb{E}[D_{\mathrm{KL}}(\pi_{\text{old}} \,\|\, \pi_\theta)] \leq \delta$$

문제: **제약 있는 최적화는 구현이 복잡하다.** Lagrangian + conjugate gradient + line search 등.

#### PPO의 단순화 (Schulman et al. 2017)

**핵심 통찰**: KL 제약 대신, importance ratio가 $1$에서 너무 멀어지지 않게 직접 **clipping** 하면 비슷한 효과 + 훨씬 단순한 구현.

### 5.2 Importance Sampling 복기

다른 분포의 샘플로 원하는 분포의 기댓값을 추정:

$$\mathbb{E}_{x \sim p}[f(x)] = \int p(x) f(x)\, dx = \int q(x) \cdot \frac{p(x)}{q(x)} f(x)\, dx = \mathbb{E}_{x \sim q}\!\left[\frac{p(x)}{q(x)} f(x)\right]$$

여기서 $\rho(x) = p(x)/q(x)$를 **importance ratio**.

**PPO 맥락**: $\pi_{\text{old}}$로 trajectory를 수집한 뒤, $\pi_\theta$에 대한 gradient 추정에 그 데이터를 재사용하기 위해.

$$\rho_t(\theta) = \frac{\pi_\theta(a_t \mid s_t)}{\pi_{\text{old}}(a_t \mid s_t)}$$

이 ratio가 1에 가까우면 두 정책이 거의 같다는 뜻. 너무 커지거나 작아지면 importance sampling 추정의 분산이 폭증.

### 5.3 Surrogate Objective (대리 목적함수)

$\pi_{\text{old}}$의 데이터로 $\pi_\theta$의 advantage 기반 gradient를 추정:

$$\mathcal{L}^{\text{IS}}(\theta) = \mathbb{E}_{(s,a) \sim \pi_{\text{old}}}\!\left[\rho_t(\theta) \hat{A}_t\right]$$

이걸 그냥 최대화하면 $\rho_t$가 폭주할 수 있다 ($\hat{A}_t > 0$이면 $\rho_t$를 무한대로 키우려 함). 그래서 clipping이 필요.

### 5.4 PPO Clipped Objective — 본격 정의

$$\boxed{\mathcal{L}^{\text{CLIP}}(\theta) = \mathbb{E}\!\left[\min\!\left(\rho_t(\theta) \hat{A}_t,\ \mathrm{clip}(\rho_t(\theta),\ 1 - \epsilon,\ 1 + \epsilon) \hat{A}_t\right)\right]}$$

기호 정리:
- $\hat{A}_t$: advantage 추정 (보통 GAE).
- $\rho_t(\theta) = \pi_\theta(a_t \mid s_t) / \pi_{\text{old}}(a_t \mid s_t)$: importance ratio.
- $\mathrm{clip}(\rho, a, b) = \max(a, \min(b, \rho))$: $\rho$를 $[a, b]$로 잘라냄.
- $\epsilon$: clipping 파라미터. 보통 0.2.

#### 의미 — 두 경우로 나눠보기

**경우 1: $\hat{A}_t > 0$ (좋은 행동)**

직관: 이 행동의 확률을 올리고 싶음. 즉 $\rho_t$를 키우는 방향으로 $\theta$ 업데이트.

- $\rho_t \leq 1 + \epsilon$일 때: clip이 발동 안 함. $\rho_t \hat{A}_t$가 그대로 살아 있음. 정상 gradient.
- $\rho_t > 1 + \epsilon$일 때: clip된 항 $\mathrm{clip}(\rho_t, 1-\epsilon, 1+\epsilon) \hat{A}_t = (1+\epsilon) \hat{A}_t$가 더 작음. $\min$이 그쪽을 고름. **gradient는 $(1+\epsilon) \hat{A}_t$의 미분이 되는데, $1+\epsilon$이 상수이므로 gradient 0 → 더 이상 $\rho_t$를 키우지 않음.**

요약: 좋은 행동의 확률을 올리되, 옛 정책 대비 $1+\epsilon$배까지만.

**경우 2: $\hat{A}_t < 0$ (나쁜 행동)**

직관: 확률을 낮추고 싶음. 즉 $\rho_t$를 줄이는 방향.

- $\rho_t \geq 1 - \epsilon$일 때: clip 발동 안 함. 정상 gradient.
- $\rho_t < 1 - \epsilon$일 때: clip된 항 $(1-\epsilon) \hat{A}_t$가 더 크다 ($\hat{A}_t < 0$이므로 $(1-\epsilon)|\hat{A}_t|$가 더 작은 음수). $\min$이 clip 안 된 항인 $\rho_t \hat{A}_t$를 고름. **잠깐 — 이건 clip이 효과 없는 것처럼 보인다.**

실제로는 이 비대칭이 의도된 설계다:

> **나쁜 행동에 대해서는 정책을 빠르게 줄이는 것을 허용하되, 좋은 행동에 대해서는 (그 행동의 정확한 가치 추정이 부정확할 수 있으므로) 보수적으로만 키운다.**

#### "왜 min을 쓰는가"

clipped term과 unclipped term 중 **작은 쪽**을 선택. 이게 **lower bound (pessimistic estimate)**다 — PPO는 conservative하게 정책을 업데이트하는 알고리즘.

### 5.5 PPO 전체 손실

$$\mathcal{L}^{\text{PPO}}(\theta, \phi) = \mathcal{L}^{\text{CLIP}}(\theta) - c_1 \mathcal{L}^{\text{VF}}(\phi) + c_2 \mathcal{H}[\pi_\theta]$$

각 항:

- $\mathcal{L}^{\text{CLIP}}$: 위에서 정의한 clipped objective (Actor 부분).
- $\mathcal{L}^{\text{VF}}(\phi) = \mathbb{E}[(V_\phi(s_t) - G_t)^2]$: critic 회귀 손실 (Critic 부분).
- $\mathcal{H}[\pi_\theta] = -\mathbb{E}[\sum_a \pi_\theta(a|s) \log \pi_\theta(a|s)]$: 정책 엔트로피. 엔트로피 보너스로 탐색 장려.
- $c_1, c_2$: 가중치 (보통 $c_1 = 0.5$, $c_2 = 0.01$ 정도).

#### KL 정규화 변형 (PPO-Penalty)

PPO 원논문에는 clipping 대신 KL penalty를 쓰는 변형도 있다:

$$\mathcal{L}^{\text{KL}}(\theta) = \mathbb{E}\!\left[\rho_t(\theta) \hat{A}_t\right] - \beta\, D_{\mathrm{KL}}(\pi_{\text{old}} \,\|\, \pi_\theta)$$

$\beta$는 KL 정규화 강도. RLHF/GRPO에서는 보통 reference policy $\pi_{\text{ref}}$ (SFT 모델)에 대한 KL을 추가로 사용한다.

### 5.6 PPO 알고리즘 의사코드

```
초기화: π_θ, V_φ
for iteration = 1, 2, ..., M:
    # Phase 1: 데이터 수집
    π_old ← π_θ (현재 정책 복사 — frozen)
    π_old로 N개의 trajectory 수집

    # Phase 2: advantage 추정
    각 시점 t에 대해 GAE Â_t 계산 (V_φ 사용)

    # Phase 3: K epochs 동안 미니배치 학습
    for epoch = 1, ..., K:  # 보통 K = 3-10
        for 미니배치 in 데이터:
            # ratio 계산
            ρ_t = π_θ(a_t|s_t) / π_old(a_t|s_t)

            # actor 손실
            L_clip = min(ρ_t · Â_t, clip(ρ_t, 1-ε, 1+ε) · Â_t)
            L_actor = -E[L_clip]

            # critic 손실
            L_vf = E[(V_φ(s_t) - G_t)²]

            # entropy 보너스
            L_ent = E[H[π_θ(·|s_t)]]

            # 전체 손실
            L_total = L_actor + c_1 · L_vf - c_2 · L_ent

            # 업데이트
            (θ, φ) ← (θ, φ) - η · ∇(L_total)

    # π_old 폐기
```

핵심: **데이터 재사용 (K epochs)**. 이게 sample efficiency의 핵심. 단 $\rho_t$가 너무 멀어지면 clip이 항상 발동 → 학습 정체. K가 너무 크지 않게 (보통 3-10).

### 5.7 함정과 실전 팁

**보상 정규화 (reward normalization)**: 보상의 스케일이 environment마다 다르다. running mean/std로 정규화하면 hyperparameter 강건성 ↑.

**Advantage 정규화 (advantage normalization)**: 미니배치별로 $\hat{A}$를 standardize. 이게 없으면 PPO 학습이 매우 불안정. **반드시 적용**.

**Learning rate decay**: 후반에 lr 감소. linear decay나 cosine annealing.

**Gradient clipping**: 전체 gradient norm을 일정 한도(보통 0.5)로 clip. 추가 안정성.

**K epoch가 너무 크면**: $\rho_t$가 $[1-\epsilon, 1+\epsilon]$를 자주 벗어나 clip이 항상 발동. 효과적 gradient = 0이 되어 학습 정체.

**Entropy collapse**: entropy 보너스 $c_2$가 너무 작으면 정책이 빨리 deterministic해져서 탐색 부족. 너무 크면 학습 진척이 느림.

### 5.8 다음 장과의 연결

PPO는 critic $V_\phi$를 별도로 학습한다. 이게 LLM RL에서 **큰 부담** — LLM 자체가 거대한데 critic도 거대한 신경망이 되어 메모리·학습비용이 두 배 + 학습 불안정.

GRPO의 통찰: **같은 prompt에 여러 응답을 뽑아 그 그룹 평균을 baseline으로 쓰면 critic이 필요 없다.** 다음 장에서 이 통찰을 PPO와 비교하며 정리한다.

---

## 6장. PPO에서 GRPO로 — 다리 놓기

### 6.1 PPO의 부담 — Critic 모델

PPO의 advantage 추정 (방법 1, MC + V):

$$\hat{A}_t = G_t - V_\phi(s_t)$$

여기서 $V_\phi$는 별도 신경망. 문제:

1. **메모리**: actor와 비슷한 크기 → 모델 두 개.
2. **학습 안정성**: critic 회귀 손실이 잘못되면 advantage 추정이 망가져 actor 학습도 무너짐.
3. **LLM의 경우**: actor가 70B param 모델이면 critic도 그 정도 크기. 메모리·컴퓨트 부담 두 배.

### 6.2 통찰 — 왜 critic이 필요했나

Critic $V_\phi(s)$가 추정하려는 것:

$$V^\pi(s) = \mathbb{E}_{\tau \sim \pi}[G_t \mid s_t = s]$$

즉 "상태 $s$에서 받을 평균 기대 수익".

**대안적 추정**: 같은 상태 $s$에서 정책 $\pi$를 여러 번 굴리면, 그 return들의 평균이 곧 $V^\pi(s)$의 Monte Carlo 추정.

LLM RL에서는 이게 자연스럽게 가능 — "같은 prompt $q$에 대해 여러 응답을 뽑는다" = "같은 시작 상태에서 여러 trajectory".

### 6.3 GRPO의 핵심 식

같은 prompt $q$에 대해 $G$개의 응답 $\{o_1, \dots, o_G\}$를 뽑는다 ($G$는 group size, 보통 8 또는 16).

각 응답의 보상 $r_i = R(q, o_i)$를 매긴 뒤, **그룹 상대 우위 (group-relative advantage)**:

$$A_i = \frac{r_i - \mathrm{mean}(r_1, \dots, r_G)}{\mathrm{std}(r_1, \dots, r_G)}$$

이게 PPO에서의 $G_t - V_\phi(s_t)$를 대체한다:

- $\mathrm{mean}(r_1, \dots, r_G) \approx V^\pi(s_q)$의 추정 (그 prompt에서의 평균 수익).
- 분모 $\mathrm{std}$로 정규화는 advantage normalization과 같은 역할.

### 6.4 GRPO 목적함수 (PPO와의 차이만 표시)

$$\mathcal{L}_{\text{GRPO}}(\theta) = \mathbb{E}\!\left[\frac{1}{G}\sum_{i=1}^{G}\min\!\left(\rho_i A_i,\ \mathrm{clip}(\rho_i, 1-\epsilon, 1+\epsilon) A_i\right)\right] - \beta\, D_{\mathrm{KL}}\!\left[\pi_\theta \,\|\, \pi_{\text{ref}}\right]$$

PPO와의 차이:

| 항목 | PPO | GRPO |
|------|-----|------|
| Advantage 계산 | $G_t - V_\phi(s_t)$ | $(r_i - \bar{r})/\sigma_r$ |
| Critic 모델 | 필요 ($V_\phi$ 학습) | **없음** |
| Sample 단위 | trajectory step | prompt에 대한 응답 |
| KL 정규화 | (선택) $D_{\mathrm{KL}}(\pi_\text{old} \| \pi_\theta)$ | $D_{\mathrm{KL}}(\pi_\theta \| \pi_\text{ref})$ |
| 추론 비용 | 1 trajectory per prompt | $G$ trajectories per prompt |

### 6.5 GRPO의 장단점 요약

**장점**:
- Critic 모델 제거 → 메모리·컴퓨트 절감.
- 학습 안정성 ↑ (critic 학습 실패 모드가 없어짐).
- LLM에 자연스럽게 적용 (multiple sampling).

**단점**:
- 추론 비용 증가 ($G$배).
- Group이 의미 있으려면 같은 시작 상태에서 여러 sample이 가능해야 함 (LLM은 OK, 일반 RL은 환경 reset이 가능해야 함).
- $V$ 학습 자체가 유익한 신호인 경우 (long-horizon, dense reward), GRPO가 손해일 수 있음.

### 6.6 다음 학습으로

이 책자에서 다룬 모든 기초 위에 GRPO가 서 있다. 다음 단계:

1. **GRPO 원논문 정독**: Shao et al. (2024) "DeepSeekMath" — 본 책자의 도구가 그대로 쓰인다.
2. **GRPO를 multi-agent로**: `grpo-multiagent-survey.md` 참고.
3. **M²GRPO 해부**: `m2grpo-paper-deep-dive.md` — swarm 응용에 가장 가까운 사례.

---

## 부록 A. 학부 수학 빠른 복습

### A.1 Gradient

다변수 함수 $f: \mathbb{R}^d \to \mathbb{R}$의 **gradient**:

$$\nabla f = \left(\frac{\partial f}{\partial x_1}, \dots, \frac{\partial f}{\partial x_d}\right)^\top$$

기하적 의미: 점 $x$에서 $f$가 가장 빠르게 증가하는 방향. $-\nabla f$는 가장 빠르게 감소하는 방향 → **gradient descent**.

### A.2 Chain rule (연쇄 법칙)

합성 함수 $f(g(\theta))$의 gradient:

$$\frac{\partial f}{\partial \theta} = \frac{\partial f}{\partial g} \cdot \frac{\partial g}{\partial \theta}$$

벡터 변수의 경우 Jacobian 곱. 신경망 backpropagation의 본질이 이 한 줄.

### A.3 기댓값 (Expectation)

이산 분포: $\mathbb{E}[X] = \sum_x x \cdot p(x)$.

연속 분포: $\mathbb{E}[X] = \int x \cdot p(x)\, dx$.

선형성: $\mathbb{E}[aX + bY] = a\mathbb{E}[X] + b\mathbb{E}[Y]$ — 항상 성립 (독립 여부와 무관).

조건부 기댓값의 tower property:

$$\mathbb{E}[X] = \mathbb{E}[\mathbb{E}[X \mid Y]]$$

이걸 RL에서 자주 쓴다 (안쪽 기댓값을 쪼개서 계산하는 트릭).

### A.4 Log-derivative trick

$$\nabla_\theta p_\theta(x) = p_\theta(x) \cdot \nabla_\theta \log p_\theta(x)$$

이 한 줄이 policy gradient의 모든 것. 유도는 단순:

$$\nabla_\theta \log p = \frac{1}{p} \cdot \nabla_\theta p \quad \Rightarrow \quad \nabla_\theta p = p \cdot \nabla_\theta \log p$$

### A.5 Gradient Descent / Ascent

$$\theta_{k+1} = \theta_k - \eta \cdot \nabla f(\theta_k)$$

(maximization 문제는 $+\eta$로 ascent.)

- $\eta$: **learning rate / 학습률**.
- 작은 $\eta$: 안정, 느림.
- 큰 $\eta$: 빠름, 발산 위험.

확률적 변형: SGD (Stochastic Gradient Descent) — gradient 추정에 미니배치만 사용. 이게 RL의 표준.

### A.6 Importance Sampling

분포 $p$의 기댓값을 분포 $q$의 샘플로 추정:

$$\mathbb{E}_{x \sim p}[f(x)] = \mathbb{E}_{x \sim q}\!\left[\frac{p(x)}{q(x)} f(x)\right]$$

조건: $p(x) > 0$인 곳에서 $q(x) > 0$ (즉, $q$가 $p$의 support를 cover). 그렇지 않으면 추정량이 부정확.

PPO의 핵심 도구.

### A.7 KL Divergence

$$D_{\mathrm{KL}}(p \,\|\, q) = \mathbb{E}_{x \sim p}\!\left[\log \frac{p(x)}{q(x)}\right] = \int p(x) \log \frac{p(x)}{q(x)}\, dx$$

성질:
- $D_{\mathrm{KL}}(p \| q) \geq 0$, 등호는 $p = q$일 때 (Gibbs' inequality).
- **비대칭**: $D_{\mathrm{KL}}(p \| q) \neq D_{\mathrm{KL}}(q \| p)$.
- 거리 함수가 아님 (삼각 부등식 안 됨).

RL에서: 정책 변화의 "거리" 측정에 사용. TRPO/PPO/GRPO/RLHF 모두 KL 기반.

---

## 부록 B. 다음 단계

이 책자를 마쳤다면, 같은 폴더의 다음 자료로:

1. **`grpo-intuition.md`** — GRPO 직관적 설명 (5단 구조).
2. **`grpo-swarm-learning-path.md`** — 전체 학습 경로 (Stage 0~6).
3. **`grpo-multiagent-survey.md`** — Multi-agent GRPO 연구 정리.
4. **`m2grpo-paper-deep-dive.md`** — 가장 swarm-인접한 검증 논문 본격 분석.

### 추가 자료

**책 (한 권만 고르라면)**:
- Sutton & Barto, *Reinforcement Learning: An Introduction*, 2nd ed. (2018). 1-13장이 본 책자와 거의 정확히 대응. 특히 13장이 policy gradient.

**한국어 자료**:
- 김기현, *바닥부터 배우는 강화학습* — 한국어 RL 입문서 중 가장 단단.
- OpenAI Spinning Up 한국어 번역 (커뮤니티) — 코드 위주.

**논문**:
- Williams (1992) "Simple statistical gradient-following algorithms for connectionist reinforcement learning" — REINFORCE 원본.
- Schulman et al. (2015) "Trust Region Policy Optimization" — TRPO.
- Schulman et al. (2016) "High-Dimensional Continuous Control Using Generalized Advantage Estimation" — GAE.
- Schulman et al. (2017) "Proximal Policy Optimization Algorithms" — PPO.
- Shao et al. (2024) "DeepSeekMath: Pushing the Limits of Mathematical Reasoning in Open Language Models" — GRPO.

### 막혔을 때

본문에서 막힌 부분의 위치별 추천:

- 1-2장이 어려우면 → Sutton & Barto 1-3장 정독.
- 3장 policy gradient 유도가 막히면 → log-derivative trick (부록 A.4)을 손으로 다시 유도.
- 4장 GAE가 추상적이면 → Schulman et al. (2016) 논문의 Section 3 직접.
- 5장 PPO clipping이 헷갈리면 → 작은 toy example ($\hat{A}_t = +1$, $\rho_t = 1.5$, $\epsilon = 0.2$ 등)로 손계산.

### 끝맺음

이 책자의 목적은 "GRPO 한 줄을 진짜로 이해하기"였다. 즉:

$$\mathcal{L}_{\text{GRPO}} = \mathbb{E}\!\left[\frac{1}{G}\sum_i \min(\rho_i A_i, \mathrm{clip}(\rho_i, 1-\epsilon, 1+\epsilon) A_i)\right] - \beta D_{\mathrm{KL}}[\pi_\theta \| \pi_{\text{ref}}]$$

이 한 줄에 이 책자의 모든 장이 응축되어 있다. 각 기호를 보고 고개를 끄덕일 수 있다면, 이 책자의 목적은 달성된 것이다.

다음 단계는 본인의 연구 문제 — swarm formation/control에 어떻게 이 도구를 휘두를 것인가. 잘 휘두르시기를.
