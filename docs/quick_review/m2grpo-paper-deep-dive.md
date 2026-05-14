# Paper Deep-Dive: M²GRPO

> 모드: `paper-deep-dive` (concept-tutor 스킬). 대상 사용자: GRPO를 swarm formation/control에 응용하려는 ML 재학습자.
>
> 본문 fetch 상태: **완전 추출 (PDF 텍스트 추출 성공, §I-V + Algorithm 1 + Table I + 결과 그래프 텍스트 + References [1]-[32] 모두 확보)**. 단 일부 figure는 텍스트 변환 과정에서 깨졌고 (§I 도입부의 Fig.1 그림 텍스트), 수식 일부는 PDF의 글자 깨짐으로 인해 LaTeX 재구성을 명시적으로 표기함.

---

## 0. 메타정보

- **제목**: M²GRPO: Mamba-based Multi-Agent Group Relative Policy Optimization for Biomimetic Underwater Robots Pursuit
- **저자**: Yukai Feng*, Zhiheng Wu*, Zhengxing Wu (corresponding), Junwen Gu, Junzhi Yu, Min Tan
  - 소속: 중국과학원 자동화연구소(IA-CAS) / 중국과학원대학(UCAS) / 베이징대 공학원 / Baidu Inc.
  - 자금 지원: NSFC 62433021, 62373353; CAS Youth Innovation Promotion Association 2023039
- **arXiv ID**: 2604.19404v1 [cs.RO], 2026-04-21 제출
- **venue**: arXiv preprint (peer review 진행 전)
- **코드/프로젝트 페이지**: 본문 내 명시 없음. GitHub 링크나 supplementary 페이지 표기 부재 — **본문 확인 필요** (저자 페이지/lab 사이트 등 외부 채널 확인 필요)
- **라이선스**: arXiv 표준 (본문 텍스트에는 명시 없음 — WebFetch 초기 응답에서 CC BY 4.0 언급되었으나 본문 PDF 자체에는 텍스트로 확인되지 않음. **본문 확인 필요**)

**한 줄 핵심 주장 (one-line thesis)**:
> Mamba 기반 시간/관계 정책 네트워크와 그룹 정규화 어드밴티지 기반 PPO-clip 업데이트(MAGRPO)를 CTDE 패러다임 안에서 결합하여, **명시적 value/critic 네트워크 없이도** 수중 생체모방 로봇 다개체 추격(pursuit-evasion) 문제에서 MAPPO·HAPPO·MASAC를 능가한다.

**이 논문이 처음 한 것 (novelty claim)**:
1. **Mamba2 + BiMamba2 + Multi-head attention** 결합으로 시간(temporal)·관계(relational) 특징을 동시에 추출하는 분산형 정책 네트워크.
2. **GRPO를 multi-agent로 확장** — 응답(response) 그룹 대신 "동일 초기상태에서 병렬 실행한 G개 환경의 에피소드 리턴"을 그룹으로 정의하여 critic 없이 어드밴티지 산출.
3. **수중 생체모방 로봇 샤크 실증**: 4 m × 4 m 수조에서 3마리 로봇으로 실제 PE 시연.

저자들의 주장: "first integration of a Mamba-based decentralized policy with multi-agent group-relative optimization for underwater multi-robot decision-making" (Contributions 3번째 항목, §I).

---

## 1. 동기 (Motivation & Problem)

### 1.1 이전까지 어떻게 풀었나

논문은 §I에서 multi-robot pursuit-evasion(PE)을 두 갈래로 나눈다:

| 분류 | 대표 기법 | 인용 |
|------|-----------|------|
| (1) 기하/제어 prior | dynamic game theory, particle swarm optimization, graph-theoretic modeling | [13]–[15] |
| (2) Policy-learning (MARL) | MADDPG 계열, MAPPO, recurrent prediction | [16]–[22] |

저자들이 인용하는 선행 baseline:
- **MAPPO** (Yu et al., [21]): centralized critic + 파라미터 공유, MARL 표준.
- **HAPPO**: 에이전트별 trust-region 제약. 본문에서는 [n] 인용 번호가 명시되지 않음 — **본문 확인 필요** (참고문헌에서 HAPPO 직접 인용은 보이지 않으며, §IV.A 비교 baseline 설명으로만 등장).
- **MASAC**: entropy-regularized off-policy actor-critic.
- **MADDPG** ([19], [20]): multi-agent deep deterministic policy gradient.

저자 본인 선행작:
- [30] Yan et al. 2022 — biomimetic robotic shark 실세계 학습 제어.
- [31] Feng et al. 2025 — "Decentralized multirobotic fish pursuit control with attraction-enhanced reinforcement learning" — 본 논문의 직접적 전신.
- [32] Feng et al. 2025 — "MARL-MHSA" (Multi-head self-attention 기반 협조 추격) — 본 논문의 attention 구조 출처.

### 1.2 Gap (왜 부족했나)

논문이 명시한 한계점 3가지 (§I):

1. **MLP backbone의 시간 무기억성**: "memoryless static MLP mappings"는 partial observability와 long-horizon 과제에서 historical cue를 통합하지 못해 short-sighted decision을 낳음.
2. **에이전트 간 관계 모델링 부재**: 동적으로 변하는 interaction topology를 MLP가 자연스럽게 인코딩하지 못함.
3. **Value network의 비용**: Centralized critic은 multi-agent에서 credit assignment가 dilute되고 학습 자원 부담이 큼. (DeepSeek-R1/GRPO가 LLM에서 critic 제거로 비용을 줄인 흐름을 끌어옴 — [27]–[29].)

### 1.3 Research question

> "Mamba 기반 시퀀스 모델로 long-horizon partial observability를 처리하면서, GRPO 스타일의 group-normalized advantage로 critic을 제거하고도 multi-robot pursuit에서 stable·scalable 학습이 가능한가?"

추격 도메인의 비대칭성도 강조됨: 추격자(0.2 m/s) < 도망자(0.3 m/s) — 도망자가 더 빠르므로 협조가 필수 (§II.B).

---

## 2. 형식적 셋업 (Formal Setup)

### 2.1 사용 수학 대상

논문은 **Dec-POMDP (Decentralized Partially Observable MDP / 분산 부분관측 MDP)** 라는 용어를 §I과 §II.B에서 암묵적으로 사용한다 (정확한 약어 "Dec-POMDP"가 본문에 있는지는 텍스트 변환 결과에 명시적으로 나타나지 않음 — 일반적 MARL 표기로 보면 됨). CTDE 패러다임은 §I, §III.B에서 명시.

**상태/관측/행동 공간** (§III.A에서 추출):

- 에이전트 $i$의 시점 $t$ 로컬 관측:
  $$o^i_t = [s^i_t,\; g_t,\; p^i_t]$$
  - $s^i_t$: self-state (자기 상태 — 위치/속도/방위 등; 정확한 차원은 **본문 확인 필요**)
  - $g_t$: evader information (도망자 관측 정보)
  - $p^i_t$: collective features — 이웃 추격자들의 상대 위치·속도 (에이전트 $i$ 기준)
- 관측 차원: $o^i_t \in \mathbb{R}^d$ (구체적 $d$ 값은 본문에 미명시 — **본문 확인 필요**)
- 관측 히스토리: $h^i_t = [o^i_{t-L}, \dots, o^i_t] \in \mathbb{R}^{L \times d}$, 여기서 $L$은 히스토리 길이 (구체적 $L$ 값 **본문 확인 필요**)
- 행동: 연속(continuous), Gaussian 샘플링 후 $\tanh$ 스케일링 → bounded continuous action
- 에피소드 horizon: $T = 25$ steps (§III.D), 병렬 환경 $G = 10$, 총 에피소드 $E = 600$ (§III.D)

### 2.2 Mamba (선택적 SSM) — 왜 transformer/MLP 대신?

§I에서 저자들이 직접 정당화하는 부분:

- **Selective state-space model (SSM)** — Gu & Dao 2023 [23], Dao & Gu 2024 [25] (Mamba2).
- **Linear-time recurrence**: transformer의 $O(L^2)$ self-attention 대비 $O(L)$ → onboard 추론(임베디드 로봇)에 유리.
- **Selective scanning + input-dependent gating**: 긴 의존성(long-range dependency) 표현 + 낮은 연산.
- **Recurrent selective state updates**: MLP의 무기억성 한계 극복.

요약: "linear-time + long-range memory + low inference latency"가 Mamba 채택 근거. Transformer 대비는 attention 비용, MLP 대비는 시간 의존성 능력에서 우위 주장.

### 2.3 표기 규칙 (이 논문 고유)

| 기호 | 의미 |
|------|------|
| $i$ | 에이전트 인덱스 ($i = 1, \dots, N$) |
| $j$ | 병렬 환경 인덱스 ($j = 1, \dots, G$) |
| $t$ | 타임스텝 |
| $R^i_j$ | 환경 $j$에서 에이전트 $i$의 평균 episodic return |
| $\bar{R}^i$ | 에이전트 $i$의 G개 환경 평균 return |
| $\text{Std}_i(R)$ | 에이전트 $i$의 G개 환경 return 표준편차 |
| $A^i_j$ | 그룹 정규화 어드밴티지 |
| $F^{i,\text{tem}}_t$ | 시간 특징(temporal feature) |
| $F^{i,\text{rel}}_t$ | 관계 특징(relational feature) |
| $H^i_t$ | 융합된 hidden representation |
| $\mu^i_t, \sigma^i_t$ | 액션 분포 평균/표준편차 |
| $R_c$ | 추격자 capture radius |
| $d_{i,e}$ | 추격자 $i$와 도망자 $e$ 거리 |

### 2.4 가정 (Assumptions)

명시적 정리 형태로 나열되진 않으나, 본문에서 추출 가능한 가정:

1. **2D bounded environment** (§II.B): "two-dimensional bounded environment". 향후 3D 확장은 future work에 명시.
2. **추격자 동질성**: 모든 추격자는 같은 정책 $\pi_\theta$ 공유 (parameter sharing — Algorithm 1에서 단일 $\pi_i$로 표기되나 학습 중에는 공유로 보이며, "shared policy" 표현이 §I에 있음).
3. **도망자 정책 사전 학습**: evader는 DDPG로 사전 학습 (§III.D 마지막 줄). 추격자 학습 중에는 fixed.
4. **로봇 동역학**: caudal fin oscillation 기반 CPG 제어, 상태 전이는 [31]의 transition equation 사용 (§II.A "details omitted and available in the cited reference").
5. **통신 가정**: 학습 중에는 centralized info sharing, 실행 시에는 local observation only.
6. **동일 초기상태에서 병렬 rollout**: §III.B에서 "system involves N agents with each agent i performing the same task in G parallel environments" — GRPO group의 정의에 핵심. (단 "identical initial states"가 명시적인지는 §III.B 첫 문단에서 직접 보이진 않음 — Algorithm 1 line 2 "Reset environments"에서 reset이 동일 시드로 이뤄지는지는 **본문 확인 필요**.)

---

## 3. 핵심 수식 해부 (Equation Walk-through)

### 3.1 식 (1) — Temporal feature 추출

$$F^{i,\text{tem}}_t = \text{Mamba2}\bigl(\text{Linear}(h^i_t)\bigr)$$

- 좌변: 에이전트 $i$의 시점 $t$ 시간 특징 벡터.
- 우변: 히스토리 시퀀스 $h^i_t \in \mathbb{R}^{L \times d}$를 linear projection 후 Mamba2에 통과.
- **유도 스케치**: SSM의 selective scan으로 $h$ 안의 long-range 의존성을 압축. Linear time complexity로 $L$이 길어도 비용 선형.
- **직관**: "지난 $L$ 스텝의 자기 관측을 요약한 메모리 벡터" — RNN hidden state와 유사하지만 SSM의 selective gating 덕분에 어떤 시점이 중요한지 입력 의존적으로 결정.
- **베이스 GRPO와의 차이**: GRPO 자체는 sequence model을 규정하지 않음 (LLM에선 transformer). 이건 Mamba 선택의 결과.

### 3.2 식 (2) — Relational feature 추출

$$F^{i,\text{rel}}_t = \text{BiMamba2}\bigl(\text{Concat}(s^i_t,\; g_t,\; p^i_t)\bigr)$$

- 좌변: 관계 특징 벡터.
- 우변: 현재 관측의 세 구성요소를 concat한 뒤 BiMamba2(양방향 Mamba2)로 처리.
- **유도 스케치**: 이웃 에이전트 정보 $p^i_t$를 시퀀스로 보고 양방향 스캔 → 순서 의존성 없이 대칭적 관계 인코딩 (PointNet/Set transformer 동기와 비슷).
- **직관**: "내 옆에 누가 있고 도망자는 어디 있나"의 압축. 양방향이라 이웃 순서가 결과를 바꾸지 않도록 만듦.
- **GRPO 차이**: GRPO 표준에는 없음. 이 논문의 정책 네트워크 디자인 고유 부분.

### 3.3 식 (3) — Multi-head attention 융합

$$H^i_t = \text{MHA}\bigl(F^{i,\text{rel}}_t,\; F^{i,\text{tem}}_t,\; F^{i,\text{tem}}_t;\; M^{i,\text{tem}}_t\bigr)$$

- Query $Q = F^{i,\text{rel}}_t$, Key $K$ = Value $V = F^{i,\text{tem}}_t$, padding mask $M^{i,\text{tem}}_t$.
- **직관**: "현재의 관계 상황(누구랑 어디 있나)을 query로 삼아, 과거의 시간 메모리에서 가장 관련 있는 부분을 끌어옴."
- **유도 스케치**: 일반적 cross-attention 형태. 헤드 수, 차원은 §III.D의 hidden dim 64만 명시 — 헤드 수는 **본문 확인 필요**.
- **GRPO 차이**: 이 역시 정책 네트워크 디자인. GRPO 어드밴티지 산출과는 직교.

### 3.4 식 (4) — 액션 분포

$$\mu^i_t = \alpha \cdot \tanh(W_\mu H^i_t), \qquad \sigma^i_t = \text{softplus}(W_\sigma H^i_t) + \tau$$

- $W_\mu, W_\sigma$: linear projection 행렬.
- $\alpha = 2$: amplitude scaling factor (§III.D).
- $\tau = 1 \times 10^{-3}$: degeneration suppression term (분산이 0으로 collapse하는 것 방지).
- 행동: $a^i_t \sim \mathcal{N}(\mu^i_t, \sigma^i_t)$ → 샘플 후 클리핑.
- **직관**: $\tanh$로 액션을 $[-\alpha, \alpha]$에 가둠. softplus로 분산을 양수로 강제, $\tau$로 0-collapse 방지.
- **GRPO 차이**: GRPO 표준의 LLM 토큰 샘플링과 달리 연속 가우시안. 이는 PPO 표준 형태와 같음.

### 3.5 식 (5) — **그룹 정규화 어드밴티지** (이 논문의 핵심 ①)

$$A^i_j = \frac{R^i_j - \bar{R}^i}{\text{Std}_i(R) + \epsilon}, \qquad j = 1, \dots, G$$

- $R^i_j$: 환경 $j$에서 에이전트 $i$의 평균 episodic return.
- $\bar{R}^i = \frac{1}{G}\sum_{j=1}^{G} R^i_j$: 에이전트 $i$가 G개 병렬 환경에서 거둔 평균.
- $\text{Std}_i(R)$: 같은 G개 환경에 대한 표준편차.
- $\epsilon$: stabilization coefficient (작은 양수, **수치값 본문 확인 필요** — Algorithm 1에서는 `stab` 파라미터로 등장).
- **그룹의 정의**: "동일 에이전트 $i$가 G개 병렬 환경에서 만든 G개 returns" — 즉 **그룹 = 한 에이전트의 G개 trajectory**. (LLM GRPO에서 그룹 = "한 prompt에 대한 G개 응답"인 것을 multi-env rollout으로 옮긴 것.)
- **유도 스케치**: GRPO [27]–[29]의 그룹 정규화를 그대로 가져오되, "응답 분포"를 "환경 stochasticity로부터 생기는 trajectory 분포"로 대체. Critic 없이 baseline = 그룹 평균.
- **직관**: "내가 평소(병렬 환경 평균)보다 이번 rollout에서 더 잘했나?"를 z-score로 측정. 가위바위보 토너먼트에서 자기 자신의 평균 성적과 비교하는 셈.
- **GRPO와 차이**: 거의 동일한 형태. 차이는 (a) 그룹의 의미 (응답 → 병렬 trajectory), (b) 에이전트별로 분리 정규화 ($i$ 별로 $\bar{R}^i, \text{Std}_i$ 계산) — 이게 multi-agent 확장의 핵심. 즉 **각 에이전트는 자기 자신의 베이스라인을 가짐**. → credit assignment가 자연스럽게 분리됨.
- **MAPPO/HAPPO 차이**: MAPPO/HAPPO는 centralized value $V(s)$ 학습 + GAE로 어드밴티지 → critic 학습 비용 + 비정상성(non-stationarity)에 취약. 여기는 critic 자체가 없음.

### 3.6 식 (6) — **MAGRPO 클리핑 목적 함수** (핵심 ②)

$$L_i(\theta) = \mathbb{E}_{j,t}\!\left[\min\!\bigl(\rho^i_{j,t}(\theta) A^i_j,\; \text{clip}(\rho^i_{j,t}(\theta),\; 1-\epsilon,\; 1+\epsilon) A^i_j\bigr)\right]$$

$$\rho^i_{j,t}(\theta) = \frac{\pi_\theta(a^i_{j,t} \mid o^i_{j,t}, h^i_{j,t})}{\pi_{\theta_\text{old}}(a^i_{j,t} \mid o^i_{j,t}, h^i_{j,t})}$$

- $\rho^i_{j,t}$: 에이전트 $i$, 환경 $j$, 시점 $t$의 importance ratio.
- $\epsilon = 0.2$: clipping threshold (§III.D).
- $A^i_j$: 식 (5)의 그룹 정규화 어드밴티지 — **시간 $t$에 대해 같은 값** (에피소드 단위 어드밴티지).
- **유도**: PPO-clip의 표준형태에 어드밴티지 자리에 식 (5)를 꽂음. 어드밴티지가 시간 t에 의존하지 않으므로 한 에피소드 모든 step이 같은 부호의 업데이트 신호를 받음.
- **직관**: "이번 trajectory가 평균보다 좋았으면 모든 행동의 확률을 올리고, 나빴으면 내려라. 단 갑작스런 업데이트는 clip으로 막음." — REINFORCE + PPO trust region.
- **GRPO와 차이**: GRPO에서 $A$가 token 단위가 아니라 응답 전체 단위인 것과 정확히 같은 구조 (논문이 "episode-level returns"라 명시, §I).
- **PPO와 차이**: PPO는 GAE로 step별 어드밴티지. 여기는 episode 단위라 분산은 더 크지만 critic이 없음.

### 3.7 식 (7)–(9) — 보상 설계 (Reward shaping)

총 보상:
$$r^i = r^i_\text{cap} + r^i_\text{aux} + r^i_\text{safe}$$

- **Capture reward** $r^i_\text{cap}$: 추격자–도망자 거리 < $R_c$ 일 때 **+12** (§III.C).
- **Auxiliary reward**: $r^i_\text{aux} = -0.35 \, \|x_i - x_e\|$ — 도망자에 가까울수록 패널티 작음 (§III.C 식 (8)).
- **Safety reward** (§III.C 식 (9)):
  $$r^i_\text{safe} = \begin{cases} 0 & |d_i| < 1.85 \text{ m} \\ 80 \cdot (|d_i| - 1.85) & 1.85 \text{ m} \leq |d_i| < 2 \text{ m} \\ \min(2|d_i|-4,\; 12) & |d_i| \geq 2 \text{ m} \end{cases}$$
  (PDF 텍스트 변환에서 부호가 일부 어색 — 경계 접근을 막는 패널티이므로 두 번째 항은 음수여야 자연스러움. **본문 수식 확인 필요**: 80과 2의 부호/스케일이 정확히 -80인지, 또 마지막 케이스가 min/max 중 어느 것인지.)
- **Critic 없는 점**: §III.C 마지막 줄에 "team coordination is still enforced via the team-terminating capture event under CTDE centralized value estimation although $r^i$ is defined per agent" — 이 문장은 critic을 쓴다는 뉘앙스로 읽힐 수 있어 **본문 확인 필요**. (Algorithm 1과 식 (5)–(6)에는 critic 등장 안 함. 추측: 본문 표현이 어색한 영어이고 실제로는 capture event가 모든 에이전트의 episode를 종료시키므로 reward가 사실상 공유된다는 의미일 가능성.)

### 3.8 (d) Multi-agent credit assignment 방식

- **Counterfactual baseline 아님** (COMA 같은 것). 단순 group baseline (자기 자신의 G개 환경 평균).
- **공유 보상 아님**: $r^i$는 per-agent로 정의 (§III.C). 단 capture event는 팀-종료 이벤트라 사실상 sparse 부분에서 같이 보상 받음.
- **암묵적 credit assignment**: 그룹 정규화로 "이 에이전트의 이번 trajectory가 같은 에이전트의 다른 trajectory들 대비 잘했나"만 본다. 다른 에이전트들의 행동은 stochastic 환경의 일부로 흡수됨. → 단순하지만 multi-agent non-stationarity가 그룹 표준편차에 흡수되어 안정성 확보.

---

## 4. 알고리즘 (Algorithm)

### 4.1 의사코드 (Algorithm 1, 본문 그대로 정리)

```
Algorithm 1: M²GRPO
Input: Environment E, policies {π_i}_{i=1..N}, episodes E,
       horizon T, parallel envs G, agents N,
       update iters K, stabilization ε

1: for ep = 1 ... E do
2:   Reset environments
3:   Initialize histories h^i_0 and returns R^i_g
4:   for t = 1 ... T do
5:     Each agent i samples action a^i_t ~ π_i(· | o^i_t, h^i_t)
6:     (o_{t+1}, {r^i_t}_{i=1..N}) ← E.step({a^i_t}_{i=1..N})
7:     Update returns R^i_g ← R^i_g + r^i_t
8:     Store (o^i_t, h^i_t, a^i_t)
9:   end for
10:  for g = 1 ... G and i = 1 ... N do
11:    Compute mean return  R̄^i_g ← R^i_g / T
12:    Compute group-relative advantage:
            A^i_g ← (R̄^i_g − R̄^i) / (Std_g(R) + ε)
13:  end for
14:  for i = 1 ... N do
15:    Freeze old policy snapshot:  π_{old,i} ← π_i
16:    for k = 1 ... K do
17:      Compute ratio:
            ρ^i_{g,t} = π_i(a^i_{g,t} | o^i_{g,t}, h^i_{g,t}) /
                       π_{old,i}(a^i_{g,t} | o^i_{g,t}, h^i_{g,t})
18:      L ← L − PPO-clip-loss(ρ^i_{g,t}, A^i_g)
19:      Update parameters of π_i
20:    end for
21:  end for
22: end for
```

### 4.2 라인별 의미

- **Line 1–9 (Rollout 단계)**: $T$ 스텝 동안 각 에이전트가 액션 샘플링하고 보상 누적. 여기서 G개 환경은 병렬로 동시에 진행됨 (Algorithm 표기는 단일 환경처럼 보이지만 §III.B와 line 10–13의 g loop로 명시됨).
- **Line 10–13 (어드밴티지 산출)**: G개 환경 × N개 에이전트 = G×N개 평균 return $\bar{R}^i_g$. 에이전트 $i$별로 G개 값에 대한 z-score 계산.
- **Line 14–21 (정책 업데이트)**: 에이전트별로 old policy 스냅샷 잡고 K번 PPO-clip 업데이트. 어드밴티지는 episode 단위 (시간 t에 대해 동일).
- **주의**: Algorithm 자체에는 critic update가 없음 — 식 (5)–(6) 구조와 일치.

### 4.3 구현 함정 (User가 swarm 응용 시 알아둘 것)

1. **Numerical**:
   - $\text{Std}_i(R) + \epsilon$의 $\epsilon$이 너무 작으면 동일 trajectory 반복 시 분모 폭주. 일반적 GRPO에서는 $\epsilon = 10^{-6} \sim 10^{-4}$ 권장. 본문에서 "stab" 파라미터로 표시되나 **수치값 본문 확인 필요**.
   - $\sigma$의 softplus + $\tau = 10^{-3}$로 분산 collapse 방지 (식 (4)).

2. **Mamba 학습 안정성**:
   - Selective scan은 GPU 친화적이지만 짧은 시퀀스($T=25$)에선 transformer/MLP 대비 wall-clock 우위가 작을 수 있음. 본 논문은 history $L$이 별도라 $L$이 클 때 이득.
   - BiMamba2의 양방향성은 inference 시에도 양방향 스캔 필요 → 실시간 deployment 고려.
   - Padding mask (식 (3)의 $M^{i,\text{tem}}_t$)를 정확히 적용해야 invalid timestep이 attention/scan에 누설되지 않음.

3. **Efficiency**:
   - G = 10 병렬 환경, T = 25 스텝, E = 600 에피소드 → 총 step 수 = $600 \times 25 \times 10 = 1.5 \times 10^5$ env-steps × N agents. **MARL 치고 매우 적은 샘플량**. 이는 GRPO의 sample efficiency를 활용한 것 — 단 task complexity (2-pursuer vs 1-evader, 2D, 4×4 m)도 작음.
   - Critic 없음 → 메모리/연산 절약, 그러나 어드밴티지 분산 더 큼 → episode 단위로 쓰는 게 trade-off.

4. **그룹 크기 G의 trade-off**: G가 작으면 표준편차 추정 noisy → advantage scaling 불안정. G가 크면 동일 시드 rollout 비용 증가. 논문은 G=10 채택.

### 4.4 하이퍼파라미터 표 (§III.D + §IV.A에서 추출)

| 파라미터 | 값 | 출처 |
|----------|-----|------|
| 병렬 환경 G | 10 | §III.D |
| 에피소드 수 E | 600 | §III.D |
| Horizon T | 25 | §III.D |
| PPO clip $\epsilon$ | 0.2 | §III.D |
| Optimizer | Adam | §III.D |
| Learning rate | $1 \times 10^{-3}$ | §III.D |
| Hidden dimension | 64 | §III.D |
| Action amplitude $\alpha$ | 2 | §III.D |
| Degeneration suppression $\tau$ | $10^{-3}$ | §III.D |
| Exploration noise | linear anneal 0.5 → 0 | §III.D |
| Gradient norm clipping | yes (수치 미명시 — **본문 확인 필요**) | §III.D |
| 정책 업데이트 iters K | 미명시 — Algorithm 1에 K로만 표기, 수치 **본문 확인 필요** | Algorithm 1 |
| 히스토리 길이 L | **본문 확인 필요** | §III.A |
| 그룹 정규화 $\epsilon$ (stab) | **본문 확인 필요** | Algorithm 1 |
| Discount factor $\gamma$ | 명시 안 됨 (episode-level이라 unused일 가능성) — **본문 확인 필요** | — |
| KL coefficient β | **명시 없음.** 본문은 식 (6)에 KL 항 없이 PPO-clip만 사용. (GRPO 원논문은 $\beta D_{KL}$ 항이 있으나 이 논문은 생략한 것으로 보임.) |
| Capture radius $R_c$ | 본문에 수치 명시 안 됨 ("capture radius of $R_c$"로만 표기, 실험 §IV.C에서 0.3 m가 capture 거리로 등장 → $R_c = 0.3$ m로 추정) |
| 추격자 max speed | 0.2 m/s | §II.B |
| 도망자 max speed | 0.3 m/s | §II.B |
| Pool size | 4 m × 4 m | §IV.C |
| Boundary safety threshold | 1.85 m / 2 m | §III.C |
| Capture reward | +12 | §III.C |
| Auxiliary reward weight | 0.35 (per meter, negative) | §III.C |

**주의**: KL 정규화 항은 본문 식 (6)에 명시적으로 보이지 않음. GRPO 원논문 [27](DeepSeekMath)에는 $\beta \cdot D_{KL}(\pi_\theta \| \pi_\text{ref})$ 항이 있으나 본 논문은 PPO-clip만 사용. — **본문 확인 필요** (저자가 의도적으로 생략했는지, 단순 표기 누락인지).

---

## 5. 결과 (Results)

### 5.1 실험 셋업

- **시뮬레이션**: 2D bounded environment, 추격자 2~6 마리, 도망자 1마리. Episode horizon T=25.
- **도망자 정책**: (i) random policy, (ii) learned policy (DDPG로 사전 학습, [32]에서 정의된 전략).
- **실세계**: 4 m × 4 m 인도어 풀, biomimetic robot shark 3마리. Radio frequency 통신 + motion control unit. (논문 §IV.C는 추격자 2마리 + 도망자 1마리로 시연 — 원문 "three biomimetic robot sharks"라 했지만 결과 그림은 P1, P2 + E로 추격자 2.)
- **메트릭**: ① 성공률 (success rate, %), ② 평균 캡처 step 수 (efficiency), ③ scalability (추격자 수 변화 시 성공률).
- **시드**: 100 independent trials per setting (§IV.A). Seed별 분산은 본문에 표/error bar 형태로 안 보임 — 단일 평균치 보고. **Seed variance 보고 빈약**.

### 5.2 비교 baseline

| Baseline | 핵심 차이 | 본문 인용된 hyperparameter |
|----------|-----------|---------------------------|
| **MAPPO** [21] | Centralized critic + 파라미터 공유 | clip 0.2, GAE λ=0.95, γ=0.99, lr 1e-3, K=20 |
| **HAPPO** | 에이전트별 trust-region | trust-region step 0.01, γ=0.99, GAE λ=0.95, lr 1e-3, K=20 |
| **MASAC** | Off-policy entropy-regularized actor-critic | γ=0.99, temperature α=0.2, lr 1e-3, batch 256 |
| **MHPPO** | Non-sharing variant (scalability 비교에만 등장 — Fig. 6) | 본문에 명시된 hyperparameter 별도 없음 |

### 5.3 정량 결과

**Effectiveness — 2 추격자 vs 1 도망자 (Fig. 4)**:

| 방법 | Learned Escape | Random Escape |
|------|----------------|----------------|
| **M²GRPO** | **97%** | **93%** |
| HAPPO | 92% | 89% |
| MAPPO | 87% | 83% |
| MASAC | 83% | 78% |

**Efficiency — 평균 캡처 스텝 수 (Fig. 5)**:

| 방법 | Learned Escape | Random Escape |
|------|----------------|----------------|
| **M²GRPO** | **14** | **17** |
| HAPPO | 17 | 19 |
| MAPPO | 21 | 20 |
| MASAC | 23 | (수치 텍스트 변환에서 일부 깨짐 — 23 부근으로 추정, **본문 확인 필요**) |

(주: PDF 그래프의 텍스트 변환에서 일부 막대가 정확히 매핑되지 않음. 위 표는 텍스트 라인 "97 / 93 / 92 / 89 / 87 / 83 / 83 / 78"과 "14 / 17 / 17 / 19 / 21 / 20 / 23 / 23 부근" 순서를 추격자별·도망자별로 배치한 것. **숫자 매칭은 본문 그래프 직접 확인 필요**.)

**Scalability — 추격자 2~6 마리 (Fig. 6)**: M²GRPO가 모든 N에서 1위, MAPPO 2위, MHPPO와 MASAC가 N 증가 시 성능 저하. 정확 수치는 그래프에서 텍스트로 추출되지 않음 — y축 범위는 75–100% 사이.

### 5.4 Ablation (Table I, 2-pursuer vs 1-evader)

| Variant | Temporal | Relational | Backbone | Success Rate (%) | Δ |
|---------|:---:|:---:|:---:|:---:|:---:|
| Full (M²GRPO + Mamba) | ✓ | ✓ | Mamba | **92** | (0) |
| no history | – | ✓ | Mamba | 86 | −6 |
| no relation | ✓ | – | Mamba | 81 | −11 |
| MLP backbone | – | – | MLP | 66 | −26 |

**해석** (저자 §IV.B):
- Relational encoding 제거가 가장 큰 손실 (-11) → 멀티에이전트 상호작용 모델링이 가장 중요.
- Temporal modeling 제거도 의미 있는 손실 (-6).
- Mamba → MLP 교체가 누적 효과로 -26 → backbone의 시간 표현력이 결정적.

**Ablation 충실도 평가**:
- 좋은 점: 세 모듈을 분리해 봄.
- 부족한 점: Mamba vs Transformer 대조 없음 (저자가 §I에서 transformer를 비판했음에도 직접 비교 부재). LSTM/GRU와의 ablation도 없음. → "selective state-space의 가치"를 보이려면 같은 sequence-length를 transformer/LSTM으로 처리한 비교가 필요.

### 5.5 실세계 실증 (§IV.C, Fig. 7-9)

- 4 m × 4 m 풀, 추격자 2 (P1, P2) + 도망자 1 (E).
- Capture radius 0.3 m (success), 0.5 m (imminent — 노란 원).
- 한 trial timeline: t=3.84s (직접 추격) → t=9.63s → t=15.10s → 14.5s 부근에서 P1 거리 최소 (캡처 직전이지만 도망 성공) → t=23.54s → t=28.60s 코너에서 P2가 캡처.
- **성공률/통계 미보고**: 실세계 trial 횟수, 성공률, sim-to-real gap에 대한 정량 평가 없음 — "one representative experiment is presented" (§IV.C). **본문 확인 필요** (다른 trial들의 성공률 수치 보고).

### 5.6 신뢰도 평가

| 항목 | 평가 |
|------|------|
| Seed variance / 통계 유의성 | **약함**. 100 trial 평균만 보고, error bar / std / 통계 검정 부재. |
| Baseline 적정성 | 보통. MAPPO/HAPPO/MASAC는 표준 baseline이고 hyperparameter도 합리적. 단 baseline이 같은 Mamba backbone을 쓰지 않음 → "GRPO의 효과"와 "Mamba의 효과"가 혼재. (Ablation에서 부분적으로 분리하나 baseline 자체에 Mamba를 주지는 않음.) |
| Ablation 충실도 | 부분적. Transformer/LSTM 직접 비교 부재. |
| Failure case 보고 | 거의 없음. §IV.C에서 도망자가 코너 탈출하는 장면이 묘사되나 분석은 짧음. |
| 실세계 정량화 | 약함. 시연 timeline 1건. 다수 trial의 성공률/평균 step 수치 보고가 명시적이지 않음 — **본문 확인 필요**. |
| Compute 명시 | 없음. GPU/CPU 사양, wall-clock 학습 시간 미보고. |
| Hyperparameter sweep 보고 | "small-range pilot sweeps for reward coefficients" (§III.C)라 명시 — 그러나 sweep 결과는 보고 안 됨. |

---

## 6. 비판적 평가 (Critique)

### 6.1 강점

1. **명확한 critic-free 설계**: GRPO의 LLM에서의 효과를 multi-agent로 옮긴 깔끔한 적용. Algorithm 1이 단순하고 재구현이 어렵지 않음. 이 단순성은 swarm 응용에서 큰 자산.
2. **실세계 실증**: 시뮬-only 논문이 많은 분야에서 4 m × 4 m 풀 실증을 수행. Sim-to-real이 주요 contribution은 아니지만, 정책이 실제 로봇 동역학에서 동작함을 보인 것은 baseline 역할로 가치 있음.
3. **모듈러 architecture**: Temporal (Mamba2) / Relational (BiMamba2) / Fusion (MHA) 분리 → ablation이 깨끗하게 떨어짐. 사용자가 한 모듈만 교체하기 좋은 구조.
4. **계산 효율성 강조**: critic 제거 + Mamba linear time → onboard 추론 가능성 명시.

### 6.2 약점 / 한계

1. **GRPO 효과와 Mamba 효과의 혼재**: 저자들은 "GRPO + Mamba"를 baseline (MAPPO + MLP)와 비교. MAPPO에 Mamba를 붙이거나, MLP에 GRPO만 붙인 cross-grid가 ablation에 빠져 있음 → "두 기여 중 어느 쪽이 얼마나 기여했는가"가 불분명. (Table I의 "M²GRPO + MLP" 변형이 이를 부분 보완하나, MAPPO/HAPPO에 Mamba를 주는 비교는 없음.)
2. **그룹 정규화의 multi-agent 정당성 약함**: 그룹 = "한 에이전트의 G개 trajectory". 이는 single-agent rollout 분산을 baseline으로 쓰는 것과 유사 (REINFORCE with baseline의 multi-env 버전). Multi-agent credit assignment에 대한 이론적 정당화는 §III.B 끝부분 1-2 문장에 그침. Counterfactual baseline ([COMA]) 같은 명시적 multi-agent credit 분리 없이 "표준편차에 흡수된다"는 암시. → 에이전트 수가 늘면 다른 에이전트의 행동이 noise로 들어가서 분산이 커지고 신호가 약해질 가능성. Fig. 6의 N=6에서 success rate 하락이 이를 시사할 수 있음.
3. **KL 정규화 부재**: GRPO 원논문은 $\beta \cdot D_{KL}(\pi_\theta \| \pi_\text{ref})$ 항을 둠. 본 논문 식 (6)은 PPO-clip만. Reference policy drift가 누적되면 학습 후반 instability 가능 — 본문에서 다루어지지 않음. 만약 의도적 생략이라면 정당화가 필요. **본문 확인 필요**.
4. **Episode-level advantage의 sparse credit 문제**: 한 에피소드 내 모든 step에 같은 부호의 update 신호 → 좋은 trajectory 안의 나쁜 step도 강화되고 그 반대도 마찬가지. T=25라 짧아서 큰 문제는 안 되지만, swarm formation처럼 연속 제어가 길어지는 도메인에서는 step-level 신호 부재가 약점이 될 수 있음.
5. **2D 한정 + 작은 에이전트 수**: 2D bounded, 2~6 추격자, 4×4 m 풀. 진짜 swarm scale (수십~수백)은 다루지 않음. Future work에 3D 확장 명시.
6. **재현성 자료 부족**: 코드 공개 명시 없음. 시드/compute 정보 미보고. 일부 hyperparameter (K, L, group $\epsilon$ 등)가 본문에 명시되지 않음.
7. **실세계 정량 평가 빈약**: §IV.C는 한 trial의 시각적 묘사. 시뮬과 실세계 간 성공률 차이, sim-to-real gap, 통신 latency 등 정량 분석 없음.
8. **Seed variance 보고 부재**: 100-trial 평균만 보고하고 분산/error bar 없음. Bar chart 위에 숫자 한 개씩만 표시.
9. **Reward shaping의 task-specificity**: capture(+12), aux(-0.35×dist), safety(piecewise)는 PE에 강하게 맞춤. Formation에는 직접 이식 불가, 재설계 필요.

### 6.3 재현성 체크리스트

| 항목 | 상태 |
|------|------|
| 코드 공개 | 명시 없음 |
| 하이퍼 명세 | 부분적 (G, T, E, lr, clip, dim 64 명시 / K, L, β, group ε 미명시 또는 명시 부족) |
| 시드 | 미명시 |
| Compute (GPU/시간) | 미명시 |
| 실세계 robot spec | 부분적 ([30]에서 인용, 본문에 길이 0.68m, 무게 3.3kg 등 일부) |
| Random/learned evader 정책 | [32] 인용 |

### 6.4 실제 영향 평가

- **타임라인**: 2026년 4월 21일 arXiv 제출 (현재 4월 28일 기준 1주 경과). Peer review 미진행. 인용 거의 없음 — "잠재적 영향"으로만 평가 가능.
- **저자 그룹**: IA-CAS / Junzhi Yu (Fellow IEEE) 그룹은 biomimetic robot 분야에서 활발하며 [30][31][32] 등 자체 인용 흐름이 일관됨. Lab의 신뢰도는 양호.
- **사용자 응용 (swarm formation/control) 관점**:
  - **직접 baseline으로서의 가치**: 높음. Algorithm 1은 단순하고, MAGRPO 어드밴티지(식 5)는 도메인 무관 — formation에 그대로 시도 가능.
  - **위험**: GRPO의 multi-agent 확장이 가장 단순한 형태(공통 그룹 baseline)이므로, formation처럼 step-level 정밀 credit이 필요한 task에서는 약할 수 있음. 비교 baseline으로 두되 의존하지 말 것.

---

## 7. 다음 읽을 것 (Further Reading)

### 7.1 선행 (Foundational)

| 논문 | 인용 | 왜 |
|------|------|-----|
| Shao et al. 2024, **DeepSeekMath / GRPO 원조** [27] arXiv 2402.03300 | §I, §III.B | 그룹 정규화 어드밴티지의 LLM 원형. 식 (5) 직접 이해. |
| Guo et al. 2025, **DeepSeek-R1** [28] arXiv 2501.12948 | §I | GRPO를 RL post-training에 적용한 사례. |
| Mroueh 2025, "RL with Verifiable Rewards: GRPO's Effective Loss" [29] arXiv 2503.06639 | §I | GRPO의 분석적 이해. |
| Yu et al. 2022, **MAPPO** [21] | §I, §IV | MARL PPO의 표준. M²GRPO의 가장 강한 baseline. |
| Gu & Dao 2023, **Mamba** [23] arXiv 2312.00752 | §I, §III.A | Selective SSM 원조. |
| Dao & Gu 2024, **Mamba2 / SSD** [25] arXiv 2405.21060 | §III.A | 본 논문이 직접 채택한 backbone. |
| Lowe et al. 2017, **MADDPG** ([19][20] 인용 흐름) | §I | CTDE의 표준 시작점. |

### 7.2 후속/대안 (같은 도메인)

- Feng et al. 2025 [31] — 본 저자들의 직전 논문. Attention-enhanced RL for fish pursuit. M²GRPO의 직접적 전신.
- Feng et al. 2025 [32] — MARL-MHSA. Multi-head self-attention + MARL. Architecture 출처.
- Kouzeghar et al. ICRA 2023 [17] — Decentralized heterogeneous UAV swarm pursuit. 공중 도메인 비교.
- De Souza et al. 2021 [18] — Decentralized pursuit DRL. CTDE multi-pursuer 비교.
- Berlinger et al. Sci. Robot. 2021 [6] — Implicit coordination in 3D underwater fish swarm. Bio-inspired swarm 고전.

### 7.3 인접 (사용자 swarm formation 응용에 유용)

- **CTDE general**: Lowe et al. NeurIPS 2017 (MADDPG), Foerster et al. AAAI 2018 (COMA — counterfactual baseline).
- **Formation 고전**: Olfati-Saber 2006 (consensus + formation), Ren & Beard 2008 (distributed consensus).
- **MARL formation 최근**: Search "graph neural network formation reinforcement learning" — GNN + MARL 조합이 formation에 효과적.
- **GRPO-style multi-agent 확장**: 본 논문 외 multi-agent GRPO 연구는 매우 제한적 (2026.04 기준). 이 영역이 사용자에게 상대적 frontier.

---

## 부록: Swarm formation/control 응용을 위한 시사점

### A. 그대로 가져올 수 있는 것

1. **Algorithm 1 골격**: G 병렬 환경 rollout → episode-level group-relative advantage → PPO-clip update. Critic 없는 단순 구조는 formation으로 직접 이식 가능. 단, Algorithm 1을 그대로 쓰되 **reward 함수만 formation에 맞게 교체**.

2. **MAGRPO 어드밴티지 식 (5)**: $A^i_j = (R^i_j - \bar{R}^i) / (\text{Std}_i(R) + \epsilon)$ — 도메인 무관. Formation에서도 G개 환경에서 같은 에이전트의 episodic return을 z-score 정규화하면 됨.

3. **Mamba policy network**: Formation은 partial observability + 이웃 인지가 핵심 → M²GRPO의 (i) Mamba2 temporal + (ii) BiMamba2 relational + (iii) MHA fusion 구조가 잘 들어맞음.

4. **하이퍼파라미터 출발값**:
   - G = 10, T = 적당히 (formation은 25보다 길게 50–200 권장 — formation 유지가 long-horizon이라).
   - clip ε = 0.2, lr 1e-3, hidden 64 — 표준값.
   - K (PPO inner update) = **본문 확인 후 5–20 사이로 시작**.

### B. 사용자 도메인에 맞춰 바꿔야 할 것

1. **Reward 함수 전면 재설계**:
   - Capture event 같은 sparse terminal 보상 → formation에서는 "원하는 formation까지의 거리"가 dense 보상.
   - Auxiliary $-0.35 \|x_i - x_e\|$ → formation 오차 $-\|x_i - x^*_i\|$ 또는 이웃 거리 오차.
   - Safety reward는 boundary 대신 collision avoidance + 통신 범위.

2. **그룹의 정의 재고**:
   - M²GRPO처럼 "에이전트별 G개 환경"으로 갈 수도, 또는 **"한 환경 내 N개 에이전트"를 그룹으로 정의** (formation은 동질 에이전트라 가능)할 수도 있음. 후자가 step-level credit을 더 잘 줄 수 있음. 두 방식을 모두 실험할 가치가 있음.
   - Formation에서는 에이전트 동질성이 높으므로 "병렬 환경 G + 같은 step의 N 에이전트"를 합쳐 G×N 그룹으로 정규화하는 변형도 시도 가능.

3. **Episode-level vs step-level advantage**:
   - Formation은 long-horizon control이라 episode-level은 거칠 수 있음.
   - 절충: per-step 보상의 그룹 정규화 (한 step의 N 에이전트 보상을 z-score) — 이는 본 논문보다 한 단계 정교한 변형.

4. **Mamba 채택 여부**:
   - Formation의 history dependence가 강하면 (예: 동적 장애물 회피) Mamba 유지.
   - 단순 정적 formation이면 MLP + Self-attention(이웃 set)으로 시작하고, 필요 시 Mamba 추가.
   - Transformer baseline도 함께 두기 권장 (논문의 약점 보완).

5. **CTDE → 분산화 정도**:
   - 본 논문은 학습 시 환경 정보 공유, 실행 시 local. Formation에서 통신 제약이 강하면 학습 시에도 부분 공유로 제한.

### C. 가장 빠른 baseline 실험 셋업 제안

| 항목 | 제안값 |
|------|--------|
| 에이전트 수 N | 3 (시작) → 5 (확장) |
| Task | "원형 formation 유지" 또는 "Leader-follower 추적" |
| 환경 | 2D bounded, $\sim 10 \text{ m} \times 10 \text{ m}$ |
| Horizon T | 100 step (formation은 maintenance가 핵심) |
| 병렬 환경 G | 10 |
| 에피소드 E | 1000 (formation이 더 어려울 가능성) |
| Reward | $r_i = -\|x_i - x^*_i\| - \lambda_{\text{coll}} \cdot \text{collision-penalty} - \lambda_{\text{vel}} \cdot \|v_i - v_{\text{ref}}\|$ |
| 그룹 어드밴티지 | 식 (5) 그대로 시작 |
| Baseline 비교 | MAPPO (필수), Independent PPO (lower bound), MASAC (선택) |
| Ablation | (i) MLP vs Mamba backbone, (ii) episode-level vs step-level advantage, (iii) group baseline vs critic baseline |

이 셋업으로 1주일 내 첫 결과 가능. M²GRPO의 단순성이 가장 큰 장점이므로 빠르게 baseline화하고, 거기서부터 step-level credit / KL regularization / counterfactual baseline 같은 개선을 쌓아 올리는 것이 권장 경로.

---

## 요약 한 단락

M²GRPO는 LLM에서 검증된 GRPO의 group-relative advantage를 multi-agent RL의 critic-free 학습으로 이식한 단순하면서 합리적인 시도이다. Mamba2 + BiMamba2 + Multi-head attention의 정책 네트워크는 long-horizon partial observability + multi-agent 관계 모델링을 동시에 다루는 깔끔한 구조이며, 4 m × 4 m 풀의 실세계 시연으로 sim-to-deploy 가능성을 보였다. 그러나 (1) GRPO 효과와 Mamba 효과의 cross-grid ablation 부재, (2) KL 정규화 생략의 미정당화, (3) episode-level advantage의 step-level credit 약점, (4) 시드 분산·compute·코드 미공개로 인한 재현성 부족, (5) 그룹 baseline의 multi-agent 이론적 정당화 부족이 한계로 남는다. 사용자의 swarm formation 응용에는 **단순한 baseline**으로 매우 적합하며, formation 도메인에 맞춰 reward·horizon·그룹 정의·KL 항을 추가하는 후속 개선이 자연스러운 연구 방향이 된다.
