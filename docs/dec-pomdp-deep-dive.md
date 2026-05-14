# Dec-POMDP 심층 이해: 분산 부분 관측 마르코프 결정 과정

> **대상 독자**: RL 입문자 → 중급 → 연구자 수준으로 점진적으로 진입  
> **언어 규칙**: 한국어 본문 + 영어 용어 병기 (`정책 / Policy`, `상태 / State`)  
> **작성 기준**: 2026-05-14

---

## 목차

1. [왜 Dec-POMDP가 필요한가? — 현실 문제 관점](#1-왜-dec-pomdp가-필요한가--현실-문제-관점)
2. [MDP → POMDP → Markov Game → Dec-POMDP 비교](#2-mdp--pomdp--markov-game--dec-pomdp-비교)
3. [Dec-POMDP의 수학적 정의](#3-dec-pomdp의-수학적-정의)
4. [Partial Observability가 왜 어려움을 만드는가](#4-partial-observability가-왜-어려움을-만드는가)
5. [드론 Swarm Target Search — 단계별 시뮬레이션](#5-드론-swarm-target-search--단계별-시뮬레이션)
6. [Dec-POMDP와 MARL의 관계](#6-dec-pomdp와-marl의-관계)
7. [핵심 연구 난제들](#7-핵심-연구-난제들)
8. [정리 및 요약](#8-정리-및-요약)

---

## 1. 왜 Dec-POMDP가 필요한가? — 현실 문제 관점

### 1-1. 단일 에이전트 MDP의 한계

**MDP (Markov Decision Process)**는 단일 에이전트가 환경의 **완전한 상태(State)**를 관측할 수 있다고 가정한다.

> **현실에서 이 가정이 왜 무너지는가?**

드론 한 대가 도시 전체를 탐색한다고 상상해보자. MDP는 이 드론이 다음을 알고 있다고 가정한다:

- 도시 전체의 지도와 지형
- 모든 장애물의 위치
- 목표 대상의 현재 위치

이것은 **전지전능한 에이전트(Omniscient Agent)** 가정이다. 실제로는:
- 드론의 카메라 시야는 반경 수십 미터에 불과
- GPS 오차가 존재
- 건물 뒤 사각지대 존재

**MDP의 한계 요약:**
- 완전 관측 가능성(Full Observability) 가정 → 현실 불가
- 단일 에이전트 → 복잡한 작업의 확장성 부재
- Joint state 관리 불가 → Multi-agent 문제 표현 불가능

---

### 1-2. POMDP가 무엇을 해결하는가

**POMDP (Partially Observable MDP)**는 MDP의 완전 관측 가정을 제거한다.

에이전트는 이제 실제 상태 $s$를 직접 보지 못하고, 상태에서 파생된 **관측값(Observation)** $o$만 받는다.

$$o \sim O(s, a)$$

> **핵심 통찰**: 에이전트는 자신이 어떤 상태에 있는지 *확신할 수 없다*.

대신 에이전트는 **믿음 상태(Belief State)** $b(s)$를 유지한다:

$$b(s) = P(s \,|\, h_t)$$

여기서 $h_t = (o_1, a_1, o_2, a_2, \ldots, o_t)$는 지금까지의 관측·행동 이력(History)이다.

**POMDP가 해결하는 것:**
- 센서 노이즈 처리 가능
- 사각지대·불완전 정보 환경 모델링
- 에이전트의 불확실성을 명시적으로 표현

**POMDP가 여전히 해결 못하는 것:**
- 여전히 단일 에이전트 가정
- 다른 에이전트들의 존재와 의도 모델링 불가

---

### 1-3. Multi-agent 환경에서 Centralized MDP의 한계

여러 드론이 협력할 때, 가장 단순한 접근은 **중앙집중식 MDP(Centralized MDP)**이다: 모든 에이전트를 하나의 거대한 단일 에이전트로 취급한다.

**중앙집중식 접근의 문제점:**

| 문제 | 구체적 이유 | 규모 예시 |
|------|------------|----------|
| **행동 공간 폭발(Action Space Explosion)** | 각 에이전트가 5개 행동 → n개 에이전트면 $5^n$개 조합 | 드론 10대: $5^{10} \approx 10^7$ |
| **실시간 통신 불가** | 중앙 컨트롤러와 모든 에이전트가 실시간 전 상태 공유 필요 | 전장 환경에서 통신 차단 시 전체 시스템 마비 |
| **단일 실패점(Single Point of Failure)** | 중앙 컨트롤러 손상 → 전체 시스템 붕괴 | 군집 드론의 치명적 취약점 |
| **확장성 제로** | 에이전트 1개 추가 시 전체 정책 재훈련 | 실용 불가 |
| **통신 지연(Communication Latency)** | 모든 에이전트 상태를 중앙으로 모아 처리 후 명령 송신 | 고속 환경에서 치명적 |

> **핵심 문제**: 현실 세계는 중앙집중식 정보 수집과 명령 하달이 *물리적으로* 불가능한 경우가 많다.

---

### 1-4. 왜 Decentralized + Partial Observability 조합이 중요한가

**분산(Decentralized)** + **부분 관측(Partial Observability)**의 조합은 현실 세계를 가장 충실하게 모델링한다.

```
현실 세계의 특성:
┌─────────────────────────────────────────────────────┐
│  각 에이전트는...                                    │
│  ① 자신의 센서로만 환경 관측 (partial observability) │
│  ② 독립적으로 의사결정 (decentralized execution)    │
│  ③ 다른 에이전트와 제한적으로만 통신               │
│  ④ 공동 목표를 향해 협력 (cooperation)             │
└─────────────────────────────────────────────────────┘
```

**이 조합이 포착하는 현실 시나리오:**
- 군집 드론 수색 작전: 각 드론은 자기 카메라만 볼 수 있고, 통신은 간헐적
- 자율주행 차량 군집: 각 차량은 자신의 레이더/카메라만 사용, V2V 통신은 제한적
- 로봇 창고: 로봇마다 시야 제한, 중앙 서버 의존 최소화 필요
- 검색구조 로봇: GPS 없는 건물 내 탐색, 각자 독립 판단 필수

**Dec-POMDP는 이 모든 특성을 하나의 수학적 프레임워크로 통합한다.**

---

## 2. MDP → POMDP → Markov Game → Dec-POMDP 비교

### 개념 진화 계보

```
MDP (1957, Bellman)
 └→ 완전 관측 + 단일 에이전트
    │
    ├─ 부분 관측 추가 → POMDP (1965, Astrom)
    │
    └─ 다중 에이전트 추가 → Markov Game / Stochastic Game (1994, Littman)
                              │
                              └─ 부분 관측 추가 → Dec-POMDP (2000, Bernstein et al.)
```

---

### 비교 테이블

| 기준 | **MDP** | **POMDP** | **Markov Game** | **Dec-POMDP** |
|------|---------|-----------|-----------------|---------------|
| **에이전트 수** | 1 | 1 | n (협력/경쟁) | n (협력) |
| **상태 (State)** | 완전 관측 $s_t$ | 숨겨진 $s_t$ | 완전 관측 $s_t$ | 숨겨진 $s_t$ |
| **관측 (Observation)** | $o_t = s_t$ (동일) | $o_t \sim O(s_t, a_t)$ | $o_t = s_t$ | $o_t^i \sim O(s_t, a_t)$ |
| **행동 (Action)** | $a_t \in A$ | $a_t \in A$ | $a_t^i \in A^i$ (각자) | $a_t^i \in A^i$ (각자) |
| **전이 (Transition)** | $T(s'|s,a)$ | $T(s'|s,a)$ | $T(s'|s, \mathbf{a})$ | $T(s'|s, \mathbf{a})$ |
| **보상 (Reward)** | $R(s, a)$ 단일 | $R(s, a)$ 단일 | $R^i(s, \mathbf{a})$ 개별 | $R(s, \mathbf{a})$ **공유** |
| **정책 (Policy)** | $\pi(a|s)$ | $\pi(a|b)$ (belief 기반) | $\pi^i(a^i|s)$ 각자 | $\pi^i(a^i|h^i)$ 각자 |
| **정보 공유** | 해당 없음 (1 agent) | 해당 없음 | 가능 (관측=상태) | **불가능** (부분 관측) |
| **목표** | 단일 보상 최대화 | 단일 보상 최대화 | 개별 최적화 (내쉬 균형) | **팀 공동 보상 최대화** |
| **복잡도** | PSPACE | PSPACE-완전 | PSPACE | **NEXP-완전** |

> **가장 중요한 차이**: Dec-POMDP는 Markov Game에 부분 관측을 더하면서 복잡도가 NEXP-완전으로 폭증한다. 이것이 이 문제가 근본적으로 어려운 이유다.

---

### 각 프레임워크의 핵심 질문

| 프레임워크 | 핵심 질문 |
|-----------|----------|
| MDP | "완전한 정보를 가진 에이전트가 어떻게 최적 행동을 선택하는가?" |
| POMDP | "불완전한 정보로도 최적 행동을 선택할 수 있는가?" |
| Markov Game | "여러 에이전트가 각자의 이익을 추구할 때 어떤 균형이 발생하는가?" |
| **Dec-POMDP** | **"각자 부분 정보만 가진 여러 에이전트가 어떻게 협력하여 팀 목표를 달성하는가?"** |

---

## 3. Dec-POMDP의 수학적 정의

$$\text{Dec-POMDP} = \langle I, S, \{A_i\}, T, R, \{\Omega_i\}, O, \gamma \rangle$$

각 요소를 하나씩 해부한다.

---

### 3-1. $I$ — 에이전트 집합 (Agent Set)

**수학적 의미:**
$$I = \{1, 2, \ldots, n\}$$
유한한 에이전트 인덱스 집합. $n = |I|$는 에이전트 수.

**직관적 의미:**  
"몇 명이서 팀을 이루는가?"

**실제 예시:**  
드론 5대 편대 → $I = \{1, 2, 3, 4, 5\}$  
각 드론은 고유 ID를 가지며, 이후 모든 요소에 하첨자 $i \in I$로 에이전트별 구분이 붙는다.

---

### 3-2. $S$ — 상태 공간 (State Space)

**수학적 의미:**  
$S$는 환경의 모든 가능한 상태 집합. 진짜 세계의 진실 상태 $s_t \in S$.

$$s_t \in S \quad (\text{어느 에이전트도 직접 관측 불가})$$

**직관적 의미:**  
"세계의 진실"이지만 아무도 그 진실을 직접 볼 수 없다.

**실제 예시 (드론 swarm):**  
$$s_t = (\underbrace{x_{\text{target}}, y_{\text{target}}}_{\text{표적 위치}}, \underbrace{x_1, y_1, \ldots, x_5, y_5}_{\text{드론 5대 위치}}, \underbrace{w_1, \ldots, w_k}_{\text{장애물 위치}})$$

이 전체 벡터가 $s_t$이나, 각 드론은 이 중 자신의 센서 범위 안의 정보만 알 수 있다.

---

### 3-3. $\{A_i\}$ — 에이전트별 행동 공간 (Action Spaces)

**수학적 의미:**  
$A_i$는 에이전트 $i$의 행동 집합. **결합 행동(Joint Action)**은:

$$\mathbf{a}_t = (a_t^1, a_t^2, \ldots, a_t^n) \in A_1 \times A_2 \times \cdots \times A_n = \mathbf{A}$$

**직관적 의미:**  
"각 에이전트가 무엇을 할 수 있는가?" — 그리고 이 선택들이 동시에 일어난다.

**실제 예시:**  
드론 1대의 행동: $A_i = \{\text{전진, 후진, 좌, 우, 상승, 하강, 정지}\}$ (7가지)  
드론 5대의 결합 행동: $7^5 = 16{,}807$가지 조합  
드론 100대라면: $7^{100} \approx 3 \times 10^{84}$가지 — 원자 수보다 많다.

---

### 3-4. $T$ — 전이 함수 (Transition Function)

**수학적 의미:**  
$$T: S \times \mathbf{A} \times S \to [0,1]$$
$$T(s' \,|\, s, \mathbf{a}) = P(s_{t+1} = s' \,|\, s_t = s, \mathbf{a}_t = \mathbf{a})$$

**마르코프 성질(Markov Property):** 미래 상태는 현재 상태와 현재 행동에만 의존한다. 과거 이력 $h_{t-1}$은 이미 $s_t$에 요약되어 있다.

**직관적 의미:**  
"모든 에이전트가 동시에 행동할 때 세계가 어떻게 변하는가?"

**실제 예시:**  
드론 5대가 각자 방향을 선택하면, 다음 시각의 위치는 물리 법칙에 따라 결정된다.  
표적이 이동 중이라면 표적 위치도 확률적으로 변화:
$$T(s' | s, \mathbf{a}) = P(\text{드론 5대 새 위치} \times \text{표적 새 위치} \,|\, \text{현재 상황}, \text{드론 5대 행동})$$

---

### 3-5. $R$ — 보상 함수 (Reward Function)

**수학적 의미:**  
$$R: S \times \mathbf{A} \to \mathbb{R}$$
$$r_t = R(s_t, \mathbf{a}_t)$$

**결정적 특징**: Dec-POMDP에서 보상은 **팀 공유(Team Reward)**다. 모든 에이전트가 동일한 $r_t$를 받는다.

> 이것이 Markov Game과의 핵심 차이다. Markov Game은 $R^i(s, \mathbf{a})$ (개별 보상), Dec-POMDP는 $R(s, \mathbf{a})$ (공유 보상).

**직관적 의미:**  
"팀 전체의 성과를 숫자 하나로 표현"

**실제 예시:**  
$$r_t = \begin{cases} +100 & \text{표적 발견} \\ -1 & \text{매 타임스텝 (탐색 시간 패널티)} \\ -50 & \text{드론 충돌} \end{cases}$$

---

### 3-6. $\{\Omega_i\}$ — 에이전트별 관측 공간 (Observation Spaces)

**수학적 의미:**  
$\Omega_i$는 에이전트 $i$가 받을 수 있는 관측값 집합.

$$o_t^i \in \Omega_i, \quad \forall i \in I$$

**직관적 의미:**  
"각 에이전트가 볼 수 있는 세계의 단면"

**실제 예시:**  
드론 $i$의 관측:
$$o_t^i = (\underbrace{x_i, y_i, z_i}_{\text{자신의 GPS}}, \underbrace{\Delta x, \Delta y}_{\text{시야 내 물체}}, \underbrace{d_j}_{\text{통신 범위 내 동료}})$$

- 표적이 반경 100m 밖에 있으면: 표적 정보 없음
- 다른 드론이 통신 범위 밖이면: 동료 정보 없음

---

### 3-7. $O$ — 관측 함수 (Observation Function)

**수학적 의미:**  
$$O: S \times \mathbf{A} \times \boldsymbol{\Omega} \to [0,1]$$
$$O(\mathbf{o} \,|\, s', \mathbf{a}) = P(o^1_{t+1}, \ldots, o^n_{t+1} \,|\, s_{t+1} = s', \mathbf{a}_t = \mathbf{a})$$

흔히 에이전트 간 조건부 독립을 가정하여:
$$O(\mathbf{o} \,|\, s', \mathbf{a}) = \prod_{i=1}^n O_i(o^i \,|\, s', a^i)$$

**직관적 의미:**  
"진짜 세계 상태에서 각 에이전트의 센서가 얼마나 정확하게 그 상태를 관측하는가?"

**실제 예시:**  
드론의 카메라가 표적을 탐지할 확률:
$$O_i(\text{표적 탐지} = 1 \,|\, s', a^i) = \exp\left(-\frac{\|x_i - x_{\text{target}}\|^2}{2\sigma^2}\right)$$

- 거리가 가까울수록 탐지 확률 증가
- 거리가 멀수록 관측 노이즈 증가

---

### 3-8. $\gamma$ — 할인 인수 (Discount Factor)

**수학적 의미:**  
$$\gamma \in [0, 1)$$

팀의 목표: 누적 할인 보상(Discounted Cumulative Reward) 기댓값 최대화:
$$J(\boldsymbol{\pi}) = \mathbb{E}\left[\sum_{t=0}^{\infty} \gamma^t R(s_t, \mathbf{a}_t)\right]$$

**직관적 의미:**  
"지금 당장의 보상이 미래 보상보다 얼마나 중요한가?"

- $\gamma \approx 1$: 장기 계획 중시 (드론 swarm 장거리 임무)
- $\gamma \approx 0$: 단기 보상 중시 (즉각 반응이 중요한 상황)

**실제 예시:**  
$\gamma = 0.99$이면 100 타임스텝 후 보상은 현재 가치의 $0.99^{100} \approx 0.37$배.

---

### Tuple 전체 요약

| 요소 | 의미 | 핵심 역할 |
|------|------|----------|
| $I$ | 에이전트 집합 | 팀 구성원 정의 |
| $S$ | 상태 공간 | 숨겨진 세계의 진실 |
| $\{A_i\}$ | 행동 공간들 | 각 에이전트의 선택지 |
| $T$ | 전이 함수 | 행동 → 상태 변화 |
| $R$ | (공유) 보상 함수 | 팀 성과 평가 |
| $\{\Omega_i\}$ | 관측 공간들 | 각자가 볼 수 있는 것 |
| $O$ | 관측 함수 | 상태 → 관측 노이즈 |
| $\gamma$ | 할인 인수 | 시간 선호도 |

---

## 4. Partial Observability가 왜 어려움을 만드는가

### 4-1. 숨겨진 상태 (Hidden State)

MDP에서는 에이전트가 $s_t$를 직접 관측한다. Dec-POMDP에서는 $s_t$가 **숨겨져 있다.**

```
실제 세계:     s_t (숨겨짐)
                ↓ 노이즈 관측
에이전트 1:  o_t^1 ← 세계의 일부만 봄
에이전트 2:  o_t^2 ← 다른 부분만 봄
에이전트 3:  o_t^3 ← 또 다른 부분만 봄
```

**문제의 본질:**
- 에이전트 1이 "표적을 왼쪽에서 봤다"
- 에이전트 2가 "표적을 오른쪽에서 봤다"
- 둘 다 옳을 수 있다 — 표적이 이동했을 수도, 센서 오류일 수도

어떤 것이 진실인지 아무도 모른다. 이것이 Hidden State의 핵심 문제다.

---

### 4-2. 믿음 상태 (Belief State)

Hidden State 문제의 해결책은 **확률 분포로 상태를 추적**하는 것이다.

$$b_t^i(s) = P(s_t = s \,|\, h_t^i) \quad \text{where} \quad h_t^i = (o_0^i, a_0^i, o_1^i, a_1^i, \ldots, o_t^i)$$

**Belief Update (베이즈 갱신):**

$$b_{t+1}^i(s') \propto O_i(o_{t+1}^i \,|\, s', a_t^i) \sum_{s \in S} T(s' | s, \mathbf{a}_t) b_t^i(s)$$

직관적으로:
1. 현재 믿음 $b_t^i$에서 행동 $a_t^i$ 후 예상 상태 분포 계산 (전이)
2. 새 관측 $o_{t+1}^i$가 얼마나 가능한지로 가중치 부여 (베이즈 갱신)

**왜 이것이 어려운가?**
- $|S|$가 크면 분포 전체를 유지하는 것 자체가 $O(|S|)$ 메모리·계산 필요
- Multi-agent 환경에서는 각 에이전트가 **다른 에이전트의 행동도 모른다**
  - 에이전트 $i$의 belief는 $b_t^i(s)$인데, 전이에 필요한 $\mathbf{a}_t$의 다른 에이전트 행동을 모름
  - 결합 belief $b_t(s) = P(s_t | \mathbf{h}_t)$는 $|S| \times$ 모든 이력 조합 → 비현실적

---

### 4-3. 관측 이력 (Observation History)

**단일 POMDP의 최적 정책**: $\pi^*(a | b)$ — belief 상태에만 의존

**Dec-POMDP의 각 에이전트 정책**: $\pi^i(a^i | h^i_t)$

여기서:
$$h^i_t = (o_0^i, a_0^i, o_1^i, a_1^i, \ldots, o_t^i)$$

**이력의 저주 (Curse of History):**
- 이력의 길이 $T$, 관측 공간 크기 $|\Omega_i|$, 행동 공간 크기 $|A_i|$라면
- 가능한 이력 수: $|\Omega_i|^T \cdot |A_i|^{T-1}$ — **지수적으로 증가**

드론 예시: $|\Omega_i| = 100$, $|A_i| = 7$, $T = 20$이면:
$$100^{20} \times 7^{19} \approx 10^{56}$$
가지 이력 — 은하의 별 수보다 많다.

> **통찰**: 정책을 "모든 이력에 대한 룩업 테이블"로 표현하는 것은 불가능하다. 따라서 RNN, Transformer 같은 함수 근사가 필수다.

---

### 4-4. 비정상성 (Non-Stationarity)

단일 에이전트 RL에서 환경은 **정상(Stationary)**이다 — 다른 에이전트가 없으므로.

Multi-agent Dec-POMDP에서:

```
에이전트 1의 관점에서 환경:
  s_t+1 ~ T(s'|s_t, a_t^1, a_t^2, ..., a_t^n)
                              ↑
                  다른 에이전트들의 행동 = 환경의 일부
                  그런데 이 행동들이 학습 중에 계속 변한다!
```

에이전트 2가 정책을 업데이트하면, 에이전트 1 입장에서는 **환경이 변한 것**처럼 보인다.

**결과:**
- 각 에이전트가 마치 "변화하는 환경"에서 학습하는 것과 같음
- 이론적 수렴 보장이 무너짐
- 한 에이전트의 정책 개선이 다른 에이전트를 오히려 나쁘게 만들 수 있음

---

### 4-5. 공적 할당 (Credit Assignment)

팀이 +100 보상을 받았을 때, "누가 기여했는가?"를 결정하는 문제.

**예시:**
- 드론 1: 표적을 발견하는 지역에서 정찰
- 드론 2: 드론 1이 갈 수 있도록 통로 확보
- 드론 3: 배터리 문제로 역할 못 함

팀 보상 +100은 드론 1의 공인가, 드론 2의 공인가?

$$r^{\text{team}}_t \overset{?}{\rightarrow} r^1_t, r^2_t, r^3_t$$

**관측 이력 기반 해결 불가능성:**
- 드론 1은 드론 2가 통로를 확보했는지 몰랐음
- 드론 2는 드론 1이 표적을 발견했는지 몰랐음
- 이 공헌의 인과 관계를 부분 관측만으로 추론하는 것은 근본적으로 어렵다

> **연구 과제**: Value Decomposition (QMIX, VDN)은 이 문제에 대한 대표적 접근이다.

---

### 4-6. 협력 어려움 (Coordination Difficulty)

완전 관측이라면 에이전트들은 상태를 기반으로 암묵적으로 조율 가능하다.

부분 관측에서는:
- 에이전트 1은 "표적이 북쪽에 있다"고 믿음
- 에이전트 2는 "표적이 남쪽에 있다"고 믿음
- 둘 다 북쪽(또는 남쪽)으로 가면 비효율 또는 충돌

**조율 실패의 유형:**

| 유형 | 설명 | 예시 |
|------|------|------|
| **중복 탐색** | 둘 이상이 같은 구역 탐색 | 드론 3대가 같은 지역 중복 커버 |
| **사각지대 방치** | 아무도 안 가는 구역 발생 | 중요 구역이 탐색 안 됨 |
| **행동 간섭** | 한 에이전트의 행동이 다른 에이전트 방해 | 좁은 통로에서 충돌 |
| **정보 단절** | 중요 관측이 팀에 전파 안 됨 | 표적 발견했지만 다른 드론이 모름 |

---

## 5. 드론 Swarm Target Search — 단계별 시뮬레이션

### 시나리오 설정

```
환경: 1km × 1km 도시 구역
에이전트: 드론 4대 (D1, D2, D3, D4)
목표: 이동하는 표적 1개 탐지
각 드론 센서: 반경 150m 원형 시야
통신: 반경 300m 내 동료와만 가능
표적: 5m/s 속도로 무작위 이동
```

상태 공간:
$$s_t = (x_{\text{target}}, y_{\text{target}}, x_1, y_1, \ldots, x_4, y_4, \text{batt}_1, \ldots, \text{batt}_4)$$

---

### T=0: 초기 상태

```
┌─────────────────────────────────┐
│ . . . . . . . . . . . . . . . . │
│ . D1 . . . . . . . . . . D2 . . │
│ . . . . . . . . . . . . . . . . │
│ . . . . . . . . . . . . . . . . │
│ . . . . . . . T . . . . . . . . │  T = 표적 (아무도 모름)
│ . . . . . . . . . . . . . . . . │
│ . D3 . . . . . . . . . . D4 . . │
│ . . . . . . . . . . . . . . . . │
└─────────────────────────────────┘
```

**각 드론의 관측:**

| 드론 | 관측 $o_0^i$ | 모르는 것 |
|------|------------|---------|
| D1 (좌상) | 자신의 위치, 반경 150m 내 아무것도 없음 | 표적 위치, D3·D4 위치 |
| D2 (우상) | 자신의 위치, D1이 통신 범위 밖 | 표적 위치, 나머지 드론 |
| D3 (좌하) | 자신의 위치, D1과 통신 가능 (범위 내) | 표적, D2·D4 |
| D4 (우하) | 자신의 위치, D2와 통신 가능 | 표적, D1·D3 |

> **핵심 관찰**: T=0에서 아무 드론도 표적 위치를 모른다. 각 드론의 Belief: $b_0^i(x_T, y_T) = \text{Uniform}(1\text{km}^2)$

---

### T=1~5: 탐색 단계

각 드론은 **자신의 관측 이력만**으로 행동을 선택한다.

**중앙집중식 접근이라면 (반사실):**
- 중앙 컨트롤러가 4대 드론 위치 모두 수집
- 최적 분산 탐색 패턴 계산 (4분할 커버리지)
- 각 드론에 명령 송신

**왜 중앙집중식이 현실에서 어려운가?**
1. 드론 4대 → 드론 100대로 확장 시 통신 병목
2. 도심 전파 간섭으로 중앙 통신 불안정
3. 중앙 컨트롤러 격추/파괴 시 전체 임무 실패
4. 실시간 4대 위치 전송 + 명령 수신 지연 (왕복 지연시간)

**Dec-POMDP에서 드론의 실제 행동:**
- D1: 오른쪽으로 이동 (직관적 탐색)
- D3: D1에게 "내 위치 = 좌하"를 통신 → D1의 belief 업데이트
- D2, D4: 각자 독립 탐색

---

### T=6: D3이 표적 탐지

```
┌─────────────────────────────────┐
│ . . D1→ . . . . . . . . D2 . . │
│ . . . . . . . . . . . . . . . . │
│ . . . . . . . . . . . . . . . . │
│ . D3 . . . . . . . . . . . . . │  D3의 시야 내에 T 발견!
│ . . . . [T] . . . . . . . . . . │  ← 실제 표적 위치
│ . . . . . . . . . . . . . . . . │
│ . . . . . . . . . . D4↑ . . . │
└─────────────────────────────────┘
```

**D3의 관측:** $o_6^3 = (\text{자신 위치}, \text{표적 방향 NE, 거리 120m})$

**통신 없이 협력한다면:**
- D3만 표적을 안다
- D1, D2, D4는 여전히 Uniform belief → 계속 비효율적 탐색
- D3 혼자 표적 추적 → 한 드론이 배터리 소진

**통신이 중요한 이유:**

$$o_6^3 \xrightarrow{\text{통신}} D1 \text{ (범위 내라면)}$$

D3이 D1에게 표적 위치 전파:
$$b_6^1(x_T, y_T) \leftarrow \text{D3 관측으로 갱신} \approx \mathcal{N}(\hat{x}_T, \sigma^2)$$

D1의 belief가 갑자기 집중됨 → D1이 표적 방향으로 이동 시작

**그러나 D2, D4는 통신 범위 밖:**
- D2, D4의 belief: 여전히 Uniform
- D3 ↔ D1 ↔ D2 ↔ D4 체인으로 relay 필요하지만 시간 소요

---

### T=7~10: 협력 추격 단계

**이상적 협력 시나리오:**
1. D3이 표적 좌표를 D1에게 전달 (T=6)
2. D1이 정보를 D2에게 relay (T=7, D2가 범위 내로 이동 시)
3. D3, D1이 표적 양면 포위 (T=8~9)
4. D2, D4가 도주로 차단 (T=10)

**실제 Dec-POMDP 학습으로 emergence할 협력 패턴:**
- 드론들이 **커버리지 최대화** 방향으로 자연스럽게 분산
- 표적 발견 드론이 자동으로 relay 역할 수행
- 이 패턴은 명시적으로 프로그래밍되지 않고 **보상으로부터 학습**

**Credit Assignment 문제 발생:**
- 표적을 실제로 탐지한 건 D3
- 그러나 D1이 D3을 지원 위치로 유도했다면?
- D2가 표적 도주 경로를 사전에 막았다면?

팀 보상 +100이 D3만의 공인가, D1·D2의 사전 포지셔닝 공인가?

---

### 시뮬레이션에서 배우는 핵심 교훈

| 교훈 | 내용 |
|------|------|
| **Belief 다양성** | 각 드론의 belief는 다르다. 통신 전까지는 팀의 집합적 인식이 없다 |
| **통신 = 분산 belief 동기화** | 통신은 단순 좌표 공유가 아니라 belief 병합 과정 |
| **Emergent Coordination** | 분산 정책에서도 협력 패턴이 창발한다 |
| **Centralized의 취약성** | 통신 차단 시 중앙집중식은 즉시 무력화, 분산은 유지 |

---

## 6. Dec-POMDP와 MARL의 관계

### 6-1. CTDE — 중앙 훈련 분산 실행 (Centralized Training, Decentralized Execution)

Dec-POMDP는 **실행(Execution)**에서 각 에이전트가 자신의 이력 $h^i_t$만으로 행동한다.

그러나 **훈련(Training)**에서는 더 많은 정보를 활용할 수 있다.

```
훈련 단계 (Simulation):
┌─────────────────────────────────────────┐
│ 중앙 학습 시스템이 접근 가능한 정보:       │
│  - 전체 상태 s_t (simulator에서 제공)    │
│  - 모든 에이전트의 관측 o_t^1...o_t^n   │
│  - 모든 에이전트의 행동 a_t^1...a_t^n   │
└─────────────────────────────────────────┘
           ↓ 학습 완료 후
실행 단계 (Deployment):
┌─────────────────────────────────────────┐
│ 각 에이전트는 자신만의 정보로만 행동:     │
│  - π^i(a^i | h^i_t) 만 사용            │
│  - 중앙 정보 접근 불가                  │
└─────────────────────────────────────────┘
```

**왜 CTDE가 Dec-POMDP의 해법인가?**

Dec-POMDP의 최적 해법은 NEXP-완전이라 exact solution 불가. CTDE는 훈련 중 추가 정보를 활용하여 실용적인 근사 정책을 학습한다.

---

### 6-2. VDN — Value Decomposition Network

**핵심 아이디어:**
$$Q_{\text{tot}}(s, \mathbf{a}) = \sum_{i=1}^n Q_i(h^i, a^i)$$

팀 Q값을 개별 에이전트 Q값의 합으로 분해.

**Dec-POMDP와의 연결:**
- Credit Assignment 해결 시도: $Q_i$가 에이전트 $i$의 기여를 표현
- 분산 실행 가능: 각 에이전트는 자신의 $Q_i$만으로 greedy 행동 선택
- **한계**: 합 구조가 너무 단순 — 에이전트 간 복잡한 의존성 표현 불가

---

### 6-3. QMIX — Monotone Mixing Network

**VDN의 한계 극복:**
$$Q_{\text{tot}}(s, \mathbf{a}) = f_{\text{mix}}(Q_1(h^1, a^1), \ldots, Q_n(h^n, a^n); s)$$

$f_{\text{mix}}$는 파라미터가 $s$에 의존하는 단조(Monotone) 하이퍼네트워크.

**단조 조건 (Monotonicity Constraint):**
$$\frac{\partial Q_{\text{tot}}}{\partial Q_i} \geq 0, \quad \forall i$$

**왜 단조성이 중요한가?**
- "개인 argmax = 팀 argmax" 성질 보장
- 분산 실행 시 각 에이전트가 자신의 $Q_i$를 최대화하면 팀 $Q_{\text{tot}}$도 최대화

**Dec-POMDP와의 연결:**
- 훈련 시 전체 상태 $s$ 활용 (CTDE)
- 실행 시 각 에이전트는 $Q_i(h^i, a^i)$만으로 행동 (분산 실행)
- Partial Observability → $h^i$ (이력) 기반 $Q_i$ 계산 (RNN 사용)

---

### 6-4. MADDPG — Multi-Agent Deep Deterministic Policy Gradient

**핵심 아이디어:**
- 각 에이전트 $i$의 **Critic**은 훈련 시 $(\mathbf{o}, \mathbf{a})$ 전체 접근
- 각 에이전트 $i$의 **Actor**는 실행 시 $h^i_t$만 사용

$$\nabla_{\theta^i} J = \mathbb{E}\left[\nabla_{\theta^i} \mu^i(h^i) \cdot \nabla_{a^i} Q^i(\mathbf{o}, \mathbf{a})\Big|_{a^i = \mu^i(h^i)}\right]$$

**Dec-POMDP와의 연결:**
- 연속 행동 공간의 Dec-POMDP에 적합
- Non-stationarity 완화: Critic이 다른 에이전트 행동도 고려하므로 "환경"이 안정됨
- **한계**: 에이전트 수 증가 시 중앙 Critic 입력 차원이 선형 증가

---

### 6-5. MAPPO — Multi-Agent PPO

**PPO를 CTDE 프레임워크로 확장:**

각 에이전트의 Actor:
$$\pi^i_{\theta^i}(a^i | h^i_t)$$

공유 또는 개별 Critic (훈련 시 전체 상태 접근):
$$V_\phi(s_t) \text{ 또는 } V_\phi^i(s_t, h^i_t)$$

**PPO Clip Loss:**
$$\mathcal{L}^{\text{CLIP}} = \mathbb{E}\left[\min\left(r_t(\theta^i) \hat{A}_t, \text{clip}(r_t(\theta^i), 1-\epsilon, 1+\epsilon)\hat{A}_t\right)\right]$$

**Dec-POMDP와의 연결:**
- 협력 Dec-POMDP의 공유 보상을 팀 가치 함수로 학습
- RNN 기반 Actor가 Observation History를 처리 → Partial Observability 대응
- 실전에서 QMIX보다 더 복잡한 협력 패턴 학습에 유리

---

### 6-6. Value Decomposition의 수학적 의의

**Dec-POMDP에서 최적 팀 정책:**
$$\boldsymbol{\pi}^* = \arg\max_{\boldsymbol{\pi}} \mathbb{E}\left[\sum_t \gamma^t R(s_t, \mathbf{a}_t)\right]$$

이것을 분산 실행 가능하게 분해하는 것이 Value Decomposition의 핵심.

**IGM 조건 (Individual-Global Max):**
$$\arg\max_{\mathbf{a}} Q_{\text{tot}} = (\arg\max_{a^1} Q_1, \ldots, \arg\max_{a^n} Q_n)$$

이 조건이 만족될 때만 "각자 최적 = 팀 최적" 성립.
- VDN: 합 구조로 IGM 만족
- QMIX: 단조 조건으로 IGM 만족
- QTRAN: 더 일반적 IGM 조건 만족 시도

---

### 6-7. Communication Learning

**만약 에이전트들이 통신할 수 있다면?**

```
통신을 포함한 Dec-POMDP 정책:
  π^i(a^i | h^i, m^{-i})
                 ↑
         다른 에이전트의 메시지
```

**대표 방법론:**

| 방법 | 핵심 아이디어 | Dec-POMDP 연결 |
|------|------------|--------------|
| **CommNet** (Sukhbaatar 2016) | Continuous communication vector 평균 | 전체 관측을 soft하게 공유 |
| **DIAL** (Foerster 2016) | 통신 채널도 미분 가능 gradient로 학습 | End-to-end 통신 메시지 최적화 |
| **TarMAC** | Attention 기반 선택적 통신 | 누구에게 무엇을 보낼지 학습 |
| **ATOC** | 언제 통신할지도 학습 | 통신 비용과 이점 trade-off |

**통신 = Partial Observability 완화:**
이상적인 통신은 부분 관측을 전체 관측에 가깝게 만든다. 그러나:
- 통신 대역폭 제한 → 모든 정보 공유 불가
- 통신 지연 → 오래된 정보 공유
- 통신 노이즈 → 잘못된 belief 업데이트
- 적에 의한 도청 → 보안 문제

**따라서 "무엇을, 언제, 누구에게" 통신할지 자체가 학습 과제가 된다.**

---

## 7. 핵심 연구 난제들

### 7-1. 결합 행동 공간 폭발 (Joint Action Space Explosion)

**문제:**
$$|\mathbf{A}| = \prod_{i=1}^n |A_i|$$

에이전트 $n$대, 각 5개 행동 → $5^n$개 조합.

| 에이전트 수 | 결합 행동 수 | 비유 |
|------------|-------------|------|
| 5 | 3,125 | 관리 가능 |
| 10 | 9,765,625 | 도전적 |
| 20 | $\approx 10^{13}$ | 현재 불가능 |
| 100 | $\approx 10^{69}$ | 물리적 불가 |

**대응 방법:**
- Value Decomposition (QMIX, VDN): $Q_{\text{tot}}$를 $\{Q_i\}$로 분해
- Parameter Sharing: 모든 에이전트가 동일 네트워크 파라미터 공유
- Factored MDP: 에이전트 간 희소 의존성 가정

---

### 7-2. 차원의 저주 (Curse of Dimensionality)

**상태 공간의 저주:**
$$|S| \propto \text{(연속 상태라면 무한)}$$

드론 $n$대 + 표적 $k$개 + 장애물 $m$개 → 상태 차원이 $O(n+k+m)$으로 선형 증가.

**그러나 belief 공간은:**
$$|\text{Belief Space}| = \Delta(S) = \{b : S \to [0,1], \sum_s b(s) = 1\}$$

연속이며 $|S|$-차원 확률 단체(Simplex) → 무한 차원.

**Belief 공간 탐색 자체가 불가능에 가깝다.**

---

### 7-3. 이력의 저주 (Curse of History)

앞서 4-3에서 논의. 요약:

$$|\text{가능한 이력}| = |\Omega_i|^T \cdot |A_i|^{T-1}$$

이력 기반 최적 정책의 표현 불가 → 함수 근사 필수.

**RNN/LSTM 사용 시 새로운 문제:**
- BPTT(Backpropagation Through Time) 그래디언트 소실/폭발
- 긴 시간 의존성 포착 어려움
- Transformer 사용 시 연산 비용 $O(T^2)$

---

### 7-4. 확장성 (Scalability)

**에이전트 수 증가에 따른 문제:**

```
QMIX 훈련 비용:
  - Mixer Network 입력 = n개 Q값
  - 에이전트 수 n 증가 → 선형 증가 (상대적으로 양호)

MADDPG 훈련 비용:
  - 중앙 Critic 입력 = n×(obs_dim + act_dim)
  - 에이전트 수 n 증가 → 선형 증가 (그러나 correlation 학습 어려움)

통신 기반 방법:
  - Attention 메커니즘: O(n²) 복잡도
  - 에이전트 수 증가 → 제곱 비용
```

**Open Problem**: 1000대 이상 드론 swarm의 실용적 학습 방법론 미해결.

---

### 7-5. 탐험 어려움 (Exploration Difficulty)

단일 에이전트에서 탐험(Exploration)은 이미 어렵다 (Sparse reward 문제).

Multi-agent Dec-POMDP에서:
- **결합 탐험(Joint Exploration)**: 팀 전체가 함께 좋은 행동 조합을 탐험해야 함
- **Lazy Agent 문제**: 한 에이전트가 무작위 행동 → 팀 보상 방해 → 다른 에이전트 학습 방해
- **Relative Overgeneralization**: 한 에이전트가 다른 에이전트의 나쁜 행동에 최적화 → 팀 전체 나쁜 균형에 수렴

**수학적 표현:**

협력적 탐험은 결합 정책 공간 $\Pi = \Pi_1 \times \cdots \times \Pi_n$에서 최적을 찾는 것:
$$(\pi^{1*}, \ldots, \pi^{n*}) = \arg\max_{\boldsymbol{\pi} \in \Pi} J(\boldsymbol{\pi})$$

이 공간의 크기: 단일 에이전트 정책 공간의 $n$제곱.

---

### 7-6. 창발적 협력 (Emergent Coordination)

**가장 흥미롭고 어려운 문제:**

명시적으로 협력 방법을 프로그래밍하지 않아도, 올바른 보상 설계 + 충분한 훈련으로 협력 패턴이 **창발(Emerge)**한다.

예시:
- 새 떼의 V형 편대 → 각 새는 국소 규칙만 따르지만 전체적으로 최적 형태
- 개미 군집의 최단 경로 탐색 → 페로몬 국소 규칙에서 전역 최적 창발

**연구 과제:**
- 창발된 협력이 왜 발생했는지 해석 불가 ("블랙박스")
- 원하는 협력 패턴을 유도하는 보상 설계가 어려움 (Reward Shaping)
- 훈련 환경과 다른 환경에서 창발된 협력이 무너짐 (일반화 문제)

**Emergent Communication** (창발적 통신):
학습된 통신 프로토콜은 사람이 설계하지 않았지만 효율적 정보 전달을 수행한다. 그러나:
- 해석 불가 (Compositional Structure 부재 가능)
- 새 에이전트 추가 시 프로토콜 호환성 문제

---

## 8. 정리 및 요약

### 8-1. Dec-POMDP 한 문장 정의

> **Dec-POMDP는 각자 불완전한 정보만 가진 여러 에이전트가 통신 없이 또는 제한적 통신으로 공동의 누적 보상을 최대화하도록 행동을 결정하는 분산 의사결정 수학적 프레임워크다.**

---

### 8-2. 핵심 직관 3개

**직관 1: "각자의 관측은 전체 그림의 퍼즐 조각이다"**

```
실제 세계 s_t:  ████████████████████████████
에이전트 1:     ████░░░░░░░░░░░░░░░░░░░░░░
에이전트 2:     ░░░░░░░░████░░░░░░░░░░░░░░
에이전트 3:     ░░░░░░░░░░░░░░░░████░░░░░░
팀 전체:        ████░░░░████░░░░████░░░░░░  ← 여전히 불완전
```

어떤 단일 에이전트도 전체 퍼즐을 볼 수 없다. 협력은 퍼즐 조각을 맞추는 과정이다.

**직관 2: "행동은 분산되어야 하지만 학습은 중앙에서 가능하다"**

CTDE의 핵심: 드론이 실전에서 중앙 통제 없이 날 수 있도록, 훈련 시에는 simulator에서 전체 정보를 활용해 더 나은 정책을 학습한다.

**직관 3: "불확실성은 분포로 관리하라"**

에이전트는 "표적이 어디 있는가?"를 모를 때 하나의 추측이 아니라 belief 분포 전체를 유지한다. 행동은 이 분포 전체를 고려한 최적 결정이다. 새 관측은 분포를 베이즈 업데이트한다.

---

### 8-3. 연구자들이 왜 어려워하는가

**이론적 어려움:**
- NEXP-완전 복잡도 → 어떤 다항 시간 알고리즘도 최적 해법 보장 불가
- 비정상 환경 → 수렴 이론 증명 어려움
- 부분 관측 + 분산 → 두 가지 어려움의 복합

**실용적 어려움:**
- 훈련 불안정성: Non-stationarity로 인한 발산
- 보상 설계: 팀 보상에서 개별 기여 분리
- 평가의 어려움: 학습된 협력이 진짜 최적인지 확인 불가

**수렴성의 부재:**
단일 에이전트 Q-learning은 수렴이 증명된다. Multi-agent에서는?
- 일반적 Markov Game: Nash 균형으로의 수렴 보장 없음
- 협력 Dec-POMDP: 학습된 정책이 진짜 팀 최적인지 이론적 보장 어려움

---

### 8-4. 실제 산업·군집 로봇·자율무기·Swarm/Drone 분야에서 왜 중요한가

| 분야 | Dec-POMDP가 중요한 이유 | 구체 사례 |
|------|----------------------|---------|
| **군집 드론 (Drone Swarm)** | 통신 차단 환경, 실시간 대응, 단일 실패점 제거 필요 | 군사 정찰, 재난 수색, 화재 진압 |
| **자율주행 차량** | 각 차량 센서 한계, V2X 통신 제한, 실시간 협력 필요 | 군집 주행, 교차로 협력 |
| **로봇 창고 (Robot Warehouse)** | 수백 대 로봇 실시간 충돌 회피, 중앙 서버 의존 최소화 | Amazon Robotics, 쿠팡 물류 |
| **위성 군집 (Satellite Constellation)** | 통신 지연, 부분 지구 커버리지, 자율 협력 | Starlink 위성 간 조율 |
| **수중 로봇 (Underwater AUV)** | 통신 불가능(음파 통신 초느림), 완전 분산 필수 | 해저 탐사, 파이프라인 검사 |
| **스마트 그리드** | 각 노드 국소 정보만 가용, 분산 에너지 최적화 | 재생에너지 로드 밸런싱 |
| **팀 스포츠 AI** | 각 에이전트 국소 시야, 팀 전략 협력 | OpenAI Five (Dota 2) |

**가장 중요한 응용 분야: 자율 군집 로봇/드론**

현대 무기체계와 재난 대응에서 군집 로봇의 핵심 요구사항:
1. **통신 거부 환경(Communication-Denied Environments)**: 전파 방해, 해저, 건물 내부
2. **실시간 적응**: 중앙 명령 대기 없이 즉각 대응
3. **생존성**: 일부 개체 손실 후에도 임무 지속
4. **확장성**: 드론 10대 → 1000대로 쉽게 확장

이 모든 요구사항이 Dec-POMDP 프레임워크가 직접 다루는 핵심 문제들이다.

---

### 최종 개념 맵

```
현실 문제
    ↓
"여러 에이전트가 각자 부분 정보로 협력해야 한다"
    ↓
수학적 프레임워크: Dec-POMDP ⟨I, S, {A_i}, T, R, {Ω_i}, O, γ⟩
    ↓
핵심 어려움:
  - Hidden State → Belief State 유지
  - Curse of History → RNN/Transformer 함수 근사
  - Non-stationarity → CTDE로 완화
  - Credit Assignment → Value Decomposition
  - Joint Action Space → 분해 방법론
    ↓
현대 MARL 해법:
  - CTDE (훈련/실행 분리)
  - VDN / QMIX (값 분해)
  - MADDPG / MAPPO (Actor-Critic)
  - CommNet / TarMAC (통신 학습)
    ↓
응용:
  드론 Swarm / 자율주행 / 로봇 창고 / 위성 군집 / 수중 AUV
```

---

## 참고 문헌

- Bernstein, D. S., et al. (2002). "The Complexity of Decentralized Control of Markov Decision Processes." *Mathematics of Operations Research*, 27(4), 819-840. — **Dec-POMDP의 원논문, NEXP-완전성 증명**
- Oliehoek, F. A., & Amato, C. (2016). *A Concise Introduction to Decentralized POMDPs*. Springer. — **Dec-POMDP 교과서**
- Rashid, T., et al. (2018). "QMIX: Monotonic Value Function Factorisation for Deep Multi-Agent Reinforcement Learning." *ICML 2018*. — **QMIX 원논문**
- Lowe, R., et al. (2017). "Multi-Agent Actor-Critic for Mixed Cooperative-Competitive Environments." *NeurIPS 2017*. — **MADDPG 원논문**
- Yu, C., et al. (2022). "The Surprising Effectiveness of PPO in Cooperative Multi-Agent Games." *NeurIPS 2022*. — **MAPPO 원논문**
- Sunehag, P., et al. (2018). "Value-Decomposition Networks For Cooperative Multi-Agent Learning." *AAMAS 2018*. — **VDN 원논문**

---

*작성일: 2026-05-14 | 프로젝트: 26_004-swarm-grpo | 목적: Dec-POMDP 심층 이해*
