# Unifying Temporal and Structural Credit Assignment Problems

**제목**: Unifying Temporal and Structural Credit Assignment Problems
**저자 / 소속**: Adrian K. Agogino, Kagan Tumer (NASA Ames Research Center)
**출판**: AAMAS 2004 (Third Intl. Joint Conf. on Autonomous Agents and Multiagent Systems), pp. 980–987
**소스**: https://ntrs.nasa.gov/api/citations/20040068179/downloads/20040068179.pdf (NASA NTRS 전문 PDF)
**분석일**: 2026-06-29
**우리 프로젝트 연관**: poster `references.bib`의 `difference` 인용. 우리 진단 C5(이웃-상대 advantage가 common mode 제거)의 *상위 원리*가 여기 있는지(novelty 생사) 비판 평가.

---

## 1. 한 줄 요약
단일-에이전트의 **시간적(temporal) credit assignment**와 다중-에이전트의 **구조적(structural) credit assignment**가 *동일한 문제*임을 보이고, difference reward(차이 보상)의 세 변형(DU·EDU·TDU)이 각각 Monte-carlo·Q-learning·즉시보상 학습과 등가임을 증명한다.

## 2. 문제 정의
- **구조적 CA**(다중 에이전트): 공동 과제의 결과에 *한 에이전트가 얼마나 기여*했는가.
- **시간적 CA**(시간확장 단일 에이전트): 전체 시퀀스 품질에 *한 행동이 얼마나 기여*했는가.
- 전통적으로 둘은 별개로 다뤄졌다. 저자는 둘이 **등가**임을 보여, 한 쪽의 도구·함정을 다른 쪽으로 옮긴다. 특히 MARL에서 흔한 *non-factored 보상*의 위험이 시간축에서는 "근시안(γ=0)"이라는 *명백한 결함*에 대응함을 드러낸다.

## 3. 핵심 기여
1. 단일-에이전트 MDP를 **단일-시간스텝 다중-노드** 문제로 변환(MDP의 각 상태에 노드 1개 배정) → 시간적 CA를 구조적 CA로 환원.
2. difference utility의 세 변형이 세 RL 기법과 등가임을 증명: **DU ≡ Monte-carlo**, **EDU ≡ Q-learning**, **TDU ≡ 즉시보상(γ=0)**.
3. MARL의 두 핵심 개념 **factoredness(전역과의 정렬)**와 **learnability(신호 대 잡음)**로 각 RL 기법의 장단을 재해석.
4. **함정 규명**: non-factored 유틸리티(MARL서 흔함)는 시간축의 무한 discounting(γ=0)과 등가 — 한쪽에선 자명한 결함이 다른쪽에선 숨는다.

## 4. 방법론

**정렬(factoredness).** 사적 유틸리티 $g_\eta$가 전역 $G$와 *정렬*(factored)됨은, η의 상태만 바뀌는 모든 쌍에 대해 순서가 일치하는 것:
$$
g_\eta(z)\ge g_\eta(z') \iff G(z)\ge G(z'), \qquad \forall z,z'\ \text{s.t.}\ z-z_\eta=z'-z'_\eta .
$$
($z_\eta$ = η가 영향을 주는 상태 성분; $z-z_\eta$ = 그 성분을 0으로 clamp.)

**learnability.** η 자신의 행동에 대한 민감도 / 다른 에이전트 행동에 대한 민감도의 비 — 높을수록 신호 대 잡음이 좋다.

**Difference Utility (DU).** 정렬 + 높은 learnability를 동시에 주는 정준 해:
$$
DU_\eta(z) = G(z) - G(z - z_\eta). \tag{1}
$$
둘째 항이 η에 무관하므로 **factored**이고, 다른 에이전트들의 효과(잡음)를 대거 제거하므로 **learnability**가 높다. 변형:
- **TDU**(관측 가능 성분만): $TDU_\eta = G(z^{o_\eta}) - G(z^{o_\eta}-z_\eta^{o_\eta})$ — learnability 매우 높으나 **factored 아님**.
- **EDU**(기대값으로 추정): $EDU_\eta = E[G(z)\mid z^{o_\eta}] - E[G(z-z_\eta)\mid z^{o_\eta}]$ — TDU보다 factored에 가깝다.

**시간↔구조 등가(핵심).** 단일-에이전트 MDP의 각 상태에 노드를 배정하면, $G(z)=\sum_t R_t(z)$. 노드 η의 DU는 η가 상태에 진입한 시각 $T(\eta)$ *이후* 보상의 합으로 환원:
$$
DU_\eta(z) = \sum_{t=T(\eta)}^{N} R_t(z) \tag{14}
$$
즉 **DU = (undiscounted) Monte-carlo return-to-go**. 같은 방식으로
$$
TDU_\eta(z) = R_{T(\eta)}(z^{o_\eta}) \;(\text{즉시보상},\ \gamma{=}0), \qquad
EDU_\eta(z) = R_{T(\eta)} + \max_a Q_{\eta'}(a)\ (\text{Q-learning}).
$$

> 📊 [Figure 1: 4-state MDP → 다중-노드 변환]  📊 [Figure 2/3: gridworld의 노드 분해와 "zero action"(흡수상태)로의 clamp]

## 5. 실험
별도의 대규모 벤치마크 절은 없다(이론 통합 논문). 예시 도메인으로 **4-state MDP**와 **classic gridworld**(각 격자=노드)를 사용해 변환과 등가를 *구성적으로* 입증한다. difference reward의 우월성에 대한 정량 결과는 본 논문이 아니라 인용된 선행(packet routing, congestion games, 위성 다운로드, multi-agent gridworld — [11,14,15,16])에 있다. **검증 필요**: 본 논문 자체의 수치 비교표는 없음.

## 6. 결론 및 한계
- **결론**: 구조적·시간적 CA는 한 틀이며, DU/EDU/TDU ↔ MC/Q-learning/즉시보상. factoredness·learnability 렌즈가 RL 기법의 거동(정확성↔속도)과 함정(non-factored = γ=0)을 설명.
- **한계(저자 인정)**: 단일-시간스텝 MARL과 시간확장 단일-에이전트만 다룸. **둘이 동시에 있는 multi-time-step MARL**은 더 어렵고, factored 유틸리티 유도가 미해결 — 향후 과제(당시 진행 중).

---

## 7. 비판적 평가 — 우리 C5/novelty에 대한 의미 (핵심)

### 7.1 공유되는 것 (우리 주장의 상위 원리가 여기 있다)
우리 C5("이웃-상대 credit이 협력 목적을 제거해 실패")의 **개념적 우산**이 이 논문의 **factoredness**다. 신용 신호는 전역 목적과 *정렬*되어야 하고, 정준 해는 *반사실적 제거* difference reward $G(z)-G(z-z_\eta)$이며, **local/peer 보상은 일반적으로 non-factored라 위험**하다 — 이 모두가 정확히 우리가 말한 것의 일반형이다. 따라서 "**이웃-상대 baseline이 협력 목적과 어긋날 수 있다**"는 *현상 자체*는 신규가 아니라 **factoredness 원리의 한 사례**다. (Wolpert & Tumer 계열 difference-reward 문헌 전체가 이 영역.)

### 7.2 결정적 대조 — NRPO는 *틀린* baseline을 쓴다 (이 논문 기준으로)
협력 합 목적 $G=\sum_k r_k$에서, η를 0으로 clamp하면 (η 제거 시 자기 보상만 사라진다고 보면)
$$
DU_\eta = G(z) - G(z - z_\eta) \approx r_\eta \quad(\text{상호작용 시: η의 *한계 기여*}).
$$
즉 **factored credit은 "자기 보상(또는 한계 기여)"을 *보존*** 한다 — common mode를 *지우지 않는다*. 반면 NRPO는 $r^i - \mu^{\mathcal N(i)}$로 **이웃 보상을 뺀다**. 이는 difference reward와 *연산이 다르며*, 이 논문의 기준으로 **non-factored 선택**이다. → 우리의 "common mode 제거" 진단은 곧 "**NRPO baseline은 factored가 아니다**"의 스펙트럼적 재진술이다. 게다가 우리 실험에서 **self-baseline(M²GRPO)이 살아남는 이유**도 이 틀로 깔끔히 설명된다: 자기 다른-env 평균과의 비교는 *반사실적/factored baseline에 더 가까워* common mode(=자기 기여)를 보존한다.

### 7.3 그래서 우리 novelty는 — 얇아지지만 *0은 아니다*
이 논문에 **없는** 우리 delta:
1. **스펙트럼 특성화**: peer-mean baseline = random-walk Laplacian $L_{rw}$, 그 null space($\mathbf 1$)가 곧 협력 목적($G=\sum r_i$)의 방향 → common mode를 *정확히* 소거. (이 논문은 peer-mean을 Laplacian으로 분석하지 않음.)
2. **$N$-무관성**을 null-space 성질로 규명(임의 그래프·임의 $N$).
3. **GRPO식 group-relative advantage**(2024+ 알고리즘 군)와의 연결 — 이 논문은 20년 전, 그 맥락 없음.
4. **스케일 가설의 경험적 반증**(N-scan).

**정직한 판정**: 이 논문은 우리 novelty를 *상당히 압박*한다. 핵심 *원리*(non-factored peer baseline이 협력 목적을 해친다)는 명백히 선행이다. 우리에게 남는 정직한 기여는 "**GRPO peer-mean baseline에 대한 정밀 스펙트럼 메커니즘 + $N$-무관성 + 스케일 반증**"으로, *현상 발견*이 아니라 **알려진 factoredness 결함을 새 알고리즘 군에 대해 정확히 규명·검증**한 것이다. → 포스터/논문은 반드시 **이 논문(+Wolpert·Tumer)을 우산 원리로 인용**하고, 우리 기여를 그 *위의 스펙트럼 사례*로 *축소·정직하게* 포지셔닝해야 한다. 안 그러면 "difference-reward 상식의 재발견" 공격에 그대로 노출된다.

### 7.4 추가로 불리한 함의 (정직하게)
이 논문은 *해법*(factored = difference reward)을 이미 제시한다. 우리의 hybrid/self 결과("common mode 복원하면 결국 기존 self-baseline")는 difference-reward 이론이 *이미 처방한 바*를 경험적으로 재확인한 셈이다. 즉 우리 작업의 상당 부분이 **알려진 이론의 경험적 재확인**이라는 비판이 가능하다. (반대로, critic-free·모델프리 GRPO에서 $G(z-z_\eta)$ 반사실을 *어떻게* 싸게 얻느냐는 여전히 열린 갭 — 여기에 진짜 기여 여지가 있으나 우리는 아직 안 건드림.)

- **재현성**: 이론 논문, 코드 없음(2004). 핵심 등가는 수식으로 자족적.

## 8. 관련 연구 / 읽을 논문
- D. Wolpert & K. Tumer, *Optimal Payoff Functions for Members of Collectives*, 2001 — WLU/difference reward·factoredness·learnability의 원전. **우리의 1순위 우산 인용.**
- D. Wolpert, K. Tumer, J. Frank, "Using collective intelligence to route internet traffic", NIPS 1999 [15] — difference utility의 대표 응용·정량 결과.
- Foerster et al., *Counterfactual Multi-Agent Policy Gradients (COMA)*, 2018 — difference reward의 신경망·정책경사 현대판(반사실 baseline). NRPO baseline과 직접 대비.
- Sutton & Barto, *Reinforcement Learning*, 1998 [9] — temporal CA(MC/Q/TD)의 표준.
- K. Tumer & D. Wolpert (eds.), *Collectives and the Design of Complex Systems*, 2004 [12] — factored utility 설계 전반.

---

## 결론(우리 프로젝트 관점 한 줄)
이 논문은 **우리 C5의 상위 원리(factoredness)를 이미 담고 있다.** 우리 진단은 "NRPO baseline이 non-factored"의 *스펙트럼·$N$-무관·GRPO* 사례로 *정직하게 축소*해 포지셔닝하고, 반드시 이 논문과 Wolpert·Tumer를 우산으로 인용해야 한다 — 그래야 "difference-reward 상식 재발견" 공격을 선제한다.
