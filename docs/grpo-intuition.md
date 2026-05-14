# GRPO 직관적 설명

> 모드: `intuition-first` (concept-tutor 스킬). 학부 RL 기초가 흐릿한 재학습자용.

## 0. 5분 RL 미니 복습

GRPO에 들어가기 전에 필요한 기초 6개를 짧게 훑습니다. 이미 익숙하면 1단계로 건너뛰셔도 됩니다.

### MDP (Markov Decision Process / 마르코프 결정 과정)

세계를 **상태 (state)** $s$, **행동 (action)** $a$, **보상 (reward)** $r$로 모델링합니다. 매 시점 에이전트가 상태 $s_t$를 보고 행동 $a_t$를 골라, 보상 $r_t$를 받고 다음 상태 $s_{t+1}$로 이동.

LLM RL의 경우: state = "지금까지의 토큰 시퀀스", action = "다음 토큰", episode = "한 응답 전체 생성".

### Policy / 정책 $\pi(a|s)$

상태 $s$에서 어떤 행동 $a$를 할지 결정하는 (확률) 함수. LLM에서는 정책 = LLM 자체. 파라미터 $\theta$로 표시: $\pi_\theta$.

### Return / 수익 — 우리가 최대화하고 싶은 것

trajectory $\tau = (s_0, a_0, r_0, s_1, a_1, r_1, \dots)$의 누적 보상:

$$R(\tau) = \sum_t \gamma^t r_t$$

목표: $\theta$를 조정해 $\mathbb{E}_\tau[R(\tau)]$를 최대화.

### Policy Gradient / 정책 경사 — 핵심 트릭

"한 행동의 확률을 올릴지 내릴지를, 그 행동이 가져온 보상에 비례해 결정한다."

REINFORCE 등식:

$$\nabla_\theta \mathbb{E}[R] = \mathbb{E}\!\left[\sum_t \nabla_\theta \log \pi_\theta(a_t|s_t) \cdot R_t\right]$$

직관: 보상이 양이면 해당 $(s,a)$ 페어의 log-확률을 올리는 방향. 음이면 내리는 방향.

### Advantage / 우위 $A(s,a)$

"이 행동이 평균보다 얼마나 좋았나":

$$A(s,a) = Q(s,a) - V(s)$$

- $Q(s,a)$: 그 (상태, 행동)에서의 기대 수익
- $V(s)$: 그 상태의 (정책 평균) 기대 수익 — **baseline / 기준선** 역할

왜 advantage를 쓰나: 그냥 $R$이나 $Q$를 쓰면 분산이 큼. baseline $V(s)$를 빼면 평균은 같으면서 분산만 줄어듭니다 (variance reduction).

### PPO (Proximal Policy Optimization)

Policy gradient에 두 가지 보호장치 추가:

1. **Importance ratio clipping**: 새 정책 $\pi_\theta$가 옛 정책 $\pi_{\text{old}}$에서 너무 멀어지지 않게.
2. **별도 가치 모델 $V_\phi$를 학습** — advantage 계산용 baseline.

$$\mathcal{L}^{\text{PPO}}(\theta) = \mathbb{E}\!\left[\min\!\big(\rho_t A_t,\ \mathrm{clip}(\rho_t, 1-\epsilon, 1+\epsilon)\, A_t\big)\right]$$

여기서 $\rho_t = \pi_\theta(a_t|s_t)/\pi_{\text{old}}(a_t|s_t)$.

여기까지가 GRPO를 이해하기 위한 베이스. 이제 본론.

---

## 1. 직관

**비유: 작문 시험 채점.**

선생님이 학생 8명에게 같은 작문 문제를 풀게 합니다. 작문은 "정답이 X점"이라고 절대평가하기 어렵습니다. 하지만 한 가지는 분명합니다 — **8개 답안을 서로 비교**해서 어느 것이 더 낫다는 상대평가는 가능합니다.

GRPO의 핵심:

1. **같은 질문에 여러 답을 뽑는다** ← 이게 "group"
2. **그룹 안에서 상대평가한다** — 그룹 평균보다 잘했나, 못했나
3. **잘한 답의 확률은 올리고, 못한 답의 확률은 낮춘다**

**왜 이게 필요한가**: PPO에서는 advantage 계산을 위해 **별도 가치 모델 $V_\phi$**가 필요합니다. LLM RL에서는 이 $V_\phi$ 자체가 또 하나의 거대 모델입니다 — 메모리 두 배, 학습 두 배, 불안정성 추가.

GRPO는 가치 모델을 **버립니다**. 대신 같은 질문에 대해 여러 답을 뽑아서, 그 그룹의 평균을 baseline으로 씁니다. "절대 점수" 대신 "그룹 내 등수"만 매기는 셈입니다.

---

## 2. 형식화

**Group Relative Policy Optimization (GRPO) / 그룹 상대 정책 최적화** — DeepSeek 팀의 Shao et al. (2024) "DeepSeekMath" 논문에서 제안.

같은 질의 $q$에 대해 현재 정책 $\pi_{\text{old}}$로부터 $G$개의 응답을 샘플링: $\{o_1, \dots, o_G\}$ (보통 $G = 8$ 이나 $16$).

각 응답에 보상 $r_i$를 매긴 뒤, **group-relative advantage / 그룹 상대 우위**:

$$A_i = \frac{r_i - \mathrm{mean}(r_1, \dots, r_G)}{\mathrm{std}(r_1, \dots, r_G)}$$

목적함수:

$$\mathcal{L}_{\text{GRPO}}(\theta) = \mathbb{E}\!\left[\frac{1}{G}\sum_{i=1}^{G}\min\!\big(\rho_i A_i,\ \mathrm{clip}(\rho_i, 1-\epsilon, 1+\epsilon) A_i\big)\right] - \beta\, D_{\mathrm{KL}}\!\left[\pi_\theta\,\|\,\pi_{\text{ref}}\right]$$

기호:
- $\rho_i = \pi_\theta(o_i|q)/\pi_{\text{old}}(o_i|q)$: importance ratio
- $\epsilon$: clipping 파라미터 (보통 0.2)
- $\beta$: KL 정규화 강도 (보통 0.001~0.04)
- $\pi_{\text{ref}}$: 기준 정책 (보통 SFT 모델)

---

## 3. 재직관화

수식과 비유를 항목별로 연결합니다.

| 수식 | 비유 |
|------|------|
| $r_i$ | 학생 $i$의 점수 |
| $\mathrm{mean}(r)$ | 그룹 평균 점수 |
| $r_i - \mathrm{mean}(r)$ | 평균 대비 잘했나/못했나 |
| $\mathrm{std}(r)$ | 그룹의 점수 변동 폭 |
| $A_i$ | 분산으로 정규화한 표준화 점수 (z-score) |
| $\rho_i A_i$ | "이런 답을 더/덜 자주 나오게 하자" |
| $\mathrm{clip}(\dots)$ | "단, 한 번에 너무 급하게 바꾸지 말자" |
| $\beta D_{\mathrm{KL}}$ | "원래 SFT 모델에서 너무 멀어지지 말자" |

**핵심 통찰**: PPO에서 $A_i = R_i - V_\phi(s_i)$ — baseline이 학습된 가치 모델. GRPO에서는 $A_i = (r_i - \bar{r})/\sigma_r$ — baseline이 그룹 표본 평균.

이게 가능한 이유: PPO에서 $V_\phi(s)$가 추정하려던 것은 결국 "이 상태에서의 평균 기대 수익"이었습니다. 같은 질문 $q$에 대한 $G$개 응답의 보상 평균은 그 추정의 **몬테카를로 표본 평균** — 별도 모델 없이 즉석에서 계산 가능. (단, $G$개 응답을 매번 뽑아야 하니 inference 비용은 늘어납니다.)

---

## 4. 응용

1. **Math reasoning (DeepSeek-Math, 2024)**: 수학 문제에 여러 풀이 생성, 정답 보상 (정답이면 1, 아니면 0)으로 GRPO. 가치 모델 없이 PPO 수준 성능.
2. **DeepSeek-R1 (2025)**: GRPO를 reasoning RL의 기본 도구로 사용. 큰 reasoning LLM의 핵심 학습 알고리즘.
3. **Code generation**: 같은 명세에 여러 구현, 단위 테스트 통과율로 보상.

**없었으면 어떻게?**: PPO + 가치 모델 (메모리 비싸고 학습 불안정) 또는 REINFORCE-style baseline (분산 큼, 느림). GRPO는 이 사이의 **단순함과 효율의 균형**.

---

## 5. 함정 / 오해

**오해 1**: "GRPO는 PPO와 완전히 다른 알고리즘이다."
→ 아닙니다. PPO 골격(clipping + KL)에서 advantage 계산만 그룹 상대로 바꾼 것.

**오해 2**: "Group size $G$는 클수록 좋다."
→ 메모리/컴퓨트가 비례 증가. 보통 $G = 8$이나 $16$. $G=2$는 noise 크고, $G=64$는 비용 부담.

**오해 3**: "가치 모델을 없앴으니 항상 더 좋다."
→ 같은 질문에 대해 $G$개 응답을 매번 생성해야 함 → **inference 비용 증가**. 단일 trajectory가 충분히 정보량 있는 task에서는 PPO가 더 효율적일 수 있음.

**표기 함정**: 일부 구현에서 $A_i$의 분모에 std를 안 쓰고 평균만 빼기도 합니다 (단순 leave-one-out 형태). 논문/코드의 정확한 식 확인 필요.

**헷갈리는 인접 개념**:

- **DPO (Direct Preference Optimization)**: GRPO와 자주 비교되지만 **다른 차원의 단순화**. DPO는 보상 모델 자체를 우회 (preference data를 직접 손실로). GRPO는 보상은 있는데 가치 모델만 우회.
- **REINFORCE with baseline**: 기본 아이디어 (baseline 빼기) 비슷. 차이는 baseline 출처 — 학습된 $V$ vs 같은 질의의 그룹 평균. 후자가 더 정확한 baseline (그 질의에 conditional이라 분산 작음).
- **RLOO (REINFORCE Leave-One-Out, Ahmadian et al. 2024)**: GRPO와 매우 비슷. 차이는 자기 자신을 baseline에 포함하느냐(GRPO) 빼느냐(RLOO).

---

## 6. 다음 단계

**더 깊이 가려면**:
- `paper-deep-dive` 모드로 DeepSeek-Math 논문 해부 (수식 유도, 실험 신뢰도까지)
- `compare` 모드로 PPO vs GRPO vs DPO 본격 비교

**자연스러운 다음 학습**:
- **DPO** — 보상 모델 자체를 우회하는 다른 방향의 단순화
- **RLOO** — GRPO의 leave-one-out 변형
- **KL-regularized RL 일반론** — RLHF의 표준 정규화 구조

**추천 자료**:
- Shao et al. (2024) "DeepSeekMath: Pushing the Limits of Mathematical Reasoning in Open Language Models"
- Ahmadian et al. (2024) "Back to Basics: Revisiting REINFORCE-style Optimization for RLHF"
- DeepSeek-R1 technical report (2025)
