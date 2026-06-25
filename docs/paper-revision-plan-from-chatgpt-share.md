# NRPO 논문 보완 계획

출처: 공유 대화 ["논문 투고 준비 상태"](https://chatgpt.com/share/6a322f8a-a12c-83e8-8cfc-fc0aa479ad9d)

작성일: 2026-06-17

## 목적

이 문서는 공유 대화에서 제기된 NRPO 논문 보완 사항을 카테고리별로 정리하고, 국내 학회 제출을 우선 목표로 한 실행 우선순위를 정의한다. 국제 저널 확장을 위한 항목은 별도 단계로 분리한다.

## 우선순위 기준

- **P0 제출 전 필수**: 국내 학회 제출 전에 반드시 수정해야 하는 치명적 문제. 비교 공정성, 수식 불일치, 과장된 주장, baseline 오해를 포함한다.
- **P1 강력 권장**: 국내 학회 완성도를 크게 높이는 보완. 가능하면 제출 전 반영한다.
- **P2 저널 확장**: 국제 저널 또는 상향 학회를 목표로 할 때 필요한 실험·이론 확장.
- **P3 장기 확장**: 실물 검증, 고충실도 시뮬레이션, 대규모 benchmark 등 장기 연구 항목.

## 전체 판정

현재 원고는 새로운 알고리즘 이름, 명확한 실패 현상(Signal Degradation), KL 기반 완화, N=5 대표 결과를 갖고 있어 국내 학회 논문으로 발전시킬 소재는 충분하다. 다만 지금 상태에서 가장 위험한 약점은 실험 수가 부족한 것보다 **비교 기준이 섞여 있고, 주장 범위가 실제 증거보다 강하며, 수식·용어 불일치가 남아 있다는 점**이다.

따라서 1차 목표는 실험을 무작정 늘리는 것이 아니라, 동일 기준 비교와 수식 정합성을 먼저 확보하고 주장 강도를 낮추는 것이다.

## P0 제출 전 필수 보완

### 1. 비교 공정성 및 평가 프로토콜

문제:

- MAPPO는 50k env steps, M²GRPO와 NRPO는 1,000k env steps로 비교되어 직접 우열 비교가 불공정하다.
- NRPO는 best evaluation, MAPPO/M²GRPO는 final evaluation을 사용한다.
- NRPO에는 best-to-final drift가 있으므로 NRPO만 best checkpoint를 쓰면 결과가 유리하게 보인다.

실행 계획:

- 모든 알고리즘에 대해 최소한 `best`, `final`을 함께 보고한다.
- 가능하면 N=5에서 MAPPO, M²GRPO, NRPO, NRPO+KL을 동일한 1M-step budget, 동일 seed 수, 동일 평가 주기, 동일 evaluation seed로 재정리한다.
- 계산량이 부담되면 MAPPO 50k 결과는 sample efficiency 비교로만 제한하고, 장기 1M 결과와 직접 우열 비교하지 않는다.
- 논문 문장을 다음 방향으로 수정한다.
  - 금지: "NRPO가 MAPPO와 M²GRPO보다 우수하다."
  - 권장: "제한된 50k-step budget에서는 MAPPO가 빠른 수렴을 보였고, 1M-step 장기 학습에서는 NRPO+KL이 높은 최고 성능을 보였다."
- 최종 표에는 가능하면 `initial error`, `best error`, `final error`, `reduction`, `success seeds`를 함께 넣는다.

완료 기준:

- NRPO만 best 기준으로 비교되는 표·문장이 사라진다.
- 직접 비교와 제한적 해석이 명확히 분리된다.

### 2. Laplacian 주장 범위 축소

문제:

- `r_i - mu_N(i) = (L_rw r)_i` 관계는 reward numerator에 대한 항등식이다.
- NRPO advantage 전체는 neighbor reward 표준편차로 나누며, policy-gradient update가 consensus dynamics와 동일하다는 뜻은 아니다.
- formation stability나 convergence가 이 식으로 증명된 것은 아니다.

실행 계획:

- "NRPO learning signal is mathematically equivalent to consensus dynamics"류 표현을 삭제한다.
- 다음 수준으로 제한해 표현한다.
  - 한국어: "NRPO advantage의 numerator는 random-walk graph Laplacian으로 표현되는 local consensus residual과 동일한 구조를 갖는다."
  - English: "The numerator of the neighbor-relative advantage has the same random-walk Laplacian form as a local consensus residual."
- Abstract, Introduction, Method, Conclusion의 novelty 문장도 같은 수준으로 낮춘다.

완료 기준:

- Laplacian equivalence가 advantage 전체나 학습 동역학이 아니라 numerator 구조로만 서술된다.

### 3. Signal Degradation 설명 정밀화

문제:

- 이웃 reward가 완전히 같으면 numerator도 0이므로 advantage가 자동으로 noise가 되는 것은 아니다.
- noise가 생기려면 stochastic transition, reward noise, policy sampling noise, finite-sample estimation noise, numerical error, 작은 fluctuation의 정규화 증폭을 명시해야 한다.

실행 계획:

- Signal Degradation 정의를 다음 논리로 수정한다.
  - 정책 성능이 향상되면 이웃 간 보상 차이와 neighbor reward std가 함께 작아진다.
  - 이때 작은 reward fluctuation 또는 sampling noise가 작은 denominator로 정규화되며 advantage와 gradient 변동성이 커질 수 있다.
- 간단한 noise model을 추가한다.
  - `r_i = \bar{r} + eta_i`
  - `eta_i`가 작은 neighbor std로 나누어질 때 normalized advantage의 변동성이 커질 수 있음을 설명한다.
- "sigma -> 0 therefore A -> noise"처럼 단정적인 표현은 피한다.

완료 기준:

- Signal Degradation이 단순 분모 붕괴가 아니라 noise amplification 현상으로 설명된다.

### 4. 수식·용어·구현 정합성

문제:

- reward 식에는 `lambda_1`, `lambda_2`만 있는데 Signal Degradation 분석에는 `lambda_3 v_x`가 등장한다.
- KL loss가 최대화 objective인지 최소화 loss인지 불명확하다.
- `N`이 전체 agent 수와 neighborhood size 양쪽 의미로 사용된다.
- leader reward가 정확히 수식화되어 있지 않다.

실행 계획:

- 실제 구현 기준으로 reward equation을 재작성한다.
  - formation error term
  - collision penalty
  - forward velocity reward가 있다면 `lambda_3 v_x` 포함
  - leader reward와 follower reward를 명확히 분리
- KL-regularized PPO 식을 구현과 맞춘다.
  - 최소화 loss라면 `L_total = -L_clip + beta D_KL`
  - 최대화 objective라면 KL 항은 음의 regularization으로 표현
- 기호를 분리한다.
  - `N_a`: 전체 agent 수
  - `d_i = |N(i)|`: agent i의 neighbor 수
  - `G`: parallel environment 수
- leader reward가 neighbor-relative normalization에 미치는 영향을 설명하고, N=3 한계 논의와 연결한다.

완료 기준:

- 식, 본문, 구현 설명 사이의 reward/loss/기호 불일치가 제거된다.

### 5. M²GRPO 정의 및 novelty 재검증

문제:

- 현재 원고는 M²GRPO를 "같은 agent를 G개 parallel environment에서 비교"한다고 설명한다.
- 공유 대화에서는 원 논문이 episode 내 agents 간 normalization과 parallel trajectories를 함께 언급할 수 있어 정의가 혼재되어 있다고 지적했다.
- baseline 설명이 틀리면 NRPO의 novelty 주장 자체가 약해진다.

실행 계획:

- M²GRPO 원 논문과 공개 코드 기준으로 다음을 다시 확인한다.
  - advantage가 agent 방향으로 정규화되는지
  - environment/rollout 방향으로 정규화되는지
  - episode return인지 step reward인지
  - tensor dimension이 실제 코드에서 어떻게 처리되는지
- Table 1의 M²GRPO column, NRPO row 비교를 원문 기준으로 수정한다.
- "M²GRPO를 능가한다"보다는 "우리 구현과 설정에서 비교했다"는 표현을 사용한다.
- M²GRPO가 실제 로봇 물고기 pool experiment까지 포함한다는 점을 고려해, 단순 V-formation simulation으로 선행 연구 전체를 능가한다는 뉘앙스를 피한다.

완료 기준:

- M²GRPO group definition이 원 논문/코드와 충돌하지 않는다.
- novelty가 잘못된 baseline 묘사에 기대지 않는다.

### 6. Agent Count 실험 해석 수정

문제:

- N=3,5,7 실험을 neighborhood-size scan이라고 부르지만 실제로는 전체 agent 수가 바뀐다.
- 완전 그래프에서는 degree, agent 수, 관측 차원, reward distribution, formation geometry, task difficulty가 동시에 변한다.
- "이웃 수가 4개 이상이면 구조적으로 안정적"이라는 해석은 과하다.

실행 계획:

- 제목과 본문 표현을 수정한다.
  - 기존: "Neighborhood-size scan"
  - 수정: "Agent-count and effective-neighborhood comparison"
- 결론 문장을 관찰 중심으로 낮춘다.
  - 권장: "Agent-count experiments at N=3,5,7 indicate that NRPO+KL exhibits more consistent performance in the tested five- and seven-agent configurations than in the three-agent configuration."
- H3 해석은 "pass robustness 관점에서는 N=5와 N=7에서 일관성이 관찰되었으나, 원인 귀속은 제한적"이라고 정리한다.

완료 기준:

- N=3,5,7 결과를 neighbor degree의 순수 효과로 단정하지 않는다.

### 7. 원고 형식 및 즉시 수정 항목

문제:

- 8쪽의 "SUMMARY OF THIS PAPER"는 일반 논문 구성에서 중복적이다.
- 저자·소속 placeholder, 깨진 하이픈 문자, section 표기 등이 남아 있을 수 있다.
- 참고문헌 12편은 journal 기준으로 부족하다.

실행 계획:

- 학회 양식에서 요구하지 않는다면 "SUMMARY OF THIS PAPER" 페이지를 삭제하거나 축소한다.
- 확보한 공간을 reward 정의, algorithm pseudocode, 공정한 실험 설정, Signal Degradation 분석 그림, limitations에 배분한다.
- placeholder author/affiliation, 깨진 문자, section reference, figure/table reference를 정리한다.
- 국내 학회 기준으로도 관련 연구를 20편 전후까지 보강한다.

완료 기준:

- 중복 summary가 줄고, 방법·실험·한계 설명이 늘어난다.
- placeholder와 깨진 문자가 없다.

## P1 강력 권장 보완

### 8. 결과 보고 방식 강화

실행 계획:

- 모든 결과 표에 평균뿐 아니라 표준편차를 추가한다.
- seed가 3개뿐인 경우 p-value를 강하게 주장하지 말고 seed별 raw 결과를 모두 보여준다.
- `PASS 50%`는 주 지표가 아니라 보조 지표로 내린다.
- meter 단위의 실제 오차를 함께 보고한다.
  - 예: `Initial error`, `Best error`, `Final error`, `Reduction`
- best-to-final drift gap을 별도 열 또는 그림으로 보고한다.

완료 기준:

- "72.2%" 같은 비율이 실제 제어 오차와 함께 해석된다.
- 50% PASS 기준이 임의의 주요 결론처럼 보이지 않는다.

### 9. 최소 추가 실험 3종

국내 학회 제출용 최소 보완 실험:

1. **동일 조건 비교**
   - N=5에서 MAPPO, M²GRPO, NRPO, NRPO+KL 비교
   - 가능하면 1M steps, 3 seeds, 동일 evaluation protocol

2. **KL ablation 정리**
   - 현재 β=0, 0.01, 0.1 결과를 유지하되 best와 final을 모두 보고
   - drift gap도 함께 보고

3. **Signal Degradation 지표**
   - 학습 episode에 따른 다음 중 최소 2개를 그림으로 제시
     - neighbor reward std
     - advantage std 또는 advantage variance
     - gradient norm
     - policy entropy 또는 log-std
     - evaluation formation error

완료 기준:

- 성능 향상, KL 효과, Signal Degradation 메커니즘이 각각 독립적으로 보인다.

### 10. 주장 표현 정리

피해야 할 표현:

- "statistically robust"
- "structural robustness"
- "universally stable"
- "proves stability"
- "mathematically equivalent to consensus dynamics"

권장 표현:

- "세 개의 독립 학습 seed에서 일관된 성능 개선이 관찰되었다."
- "tested configurations에서 더 일관된 성능을 보였다."
- "the numerator has a local consensus-residual structure."
- "the results suggest, rather than prove, improved stability under KL regularization."

완료 기준:

- 논문 전반의 claim strength가 현재 증거 수준과 맞는다.

## P2 국제 저널 확장 보완

### 11. Seed 및 통계 확장

실행 계획:

- 최소 5개, 가능하면 10개 training seed로 확장한다.
- 평균, 표준편차, 95% bootstrap confidence interval을 보고한다.
- MAPPO/M²GRPO 대비 paired statistical test를 수행한다.
- 실패율과 divergence 정의를 명확히 한다.
- seed별 learning curve를 supplementary 또는 appendix에 포함한다.
- validation seed와 final test seed를 분리해 checkpoint-selection bias를 줄인다.

목표:

- "관찰" 수준을 넘어 저널 리뷰에서 방어 가능한 통계적 근거를 확보한다.

### 12. Topology Degree 분리 실험

문제:

- 현재 N=3,5,7 실험은 agent 수와 neighbor degree가 동시에 변한다.

실행 계획:

- 전체 agent 수를 예를 들어 `N_a=10`으로 고정한다.
- degree만 `k in {2,4,6,9}`로 바꾸어 k-nearest-neighbor graph를 비교한다.
- 추가로 ring, random graph, radius graph, dynamic graph를 비교한다.
- graph spectrum, 특히 algebraic connectivity/Fiedler value와 성능·drift·Signal Degradation 발생 시점의 상관을 분석한다.

목표:

- "이웃 크기 효과"를 agent 수 confound 없이 검증한다.

### 13. Step Reward vs Return-to-Go 2x2 Ablation

문제:

- NRPO는 return-to-go가 아니라 instantaneous reward를 advantage로 사용한다.
- 성능 향상이 spatial neighbor 비교 때문인지 step reward 사용 때문인지 분리되어 있지 않다.

실행 계획:

| 비교 그룹 | Step reward | Episode/return-to-go |
|---|---|---|
| Parallel environments | 신규 실험 | 기존 M²GRPO |
| Spatial neighbors | 현재 NRPO | 신규 실험 |

목표:

- NRPO의 효과를 "spatial neighbor grouping"과 "step-level reward" 효과로 분해한다.

### 14. Signal Degradation 수학 분석 확장

실행 계획:

- `r_i = \bar{r} + eta_i`, `eta_i ~ (0, sigma_eta^2)` 가정에서 neighbor-relative advantage variance를 유도한다.
- variance가 neighbor degree, epsilon, reward noise에 따라 어떻게 변하는지 분석한다.
- gradient variance 또는 update instability와 연결한다.
- KL regularization이 policy drift를 어떻게 줄이는지 정성적 또는 정량적으로 설명한다.

목표:

- Signal Degradation을 단순 관찰이 아니라 새로운 failure mode의 수학적 규명으로 강화한다.

### 15. 추가 Regularization 및 안정화 비교

실행 계획:

- KL=0.1 외에 다음 대안을 비교한다.
  - variance floor
  - running reward/advantage normalization
  - entropy regularization
  - adaptive KL coefficient
  - reference policy update interval ablation
- 모든 실험은 best/final/drift gap을 함께 보고한다.

목표:

- KL이 임의의 선택이 아니라 Signal Degradation 완화에 효과적인 선택임을 보인다.

### 16. Task 및 환경 일반화

실행 계획:

- V-formation 외에 line, circle, moving formation을 추가한다.
- obstacle avoidance, observation noise, communication delay, packet loss를 추가한다.
- larger N 또는 scalable topology에서 성능을 확인한다.

목표:

- NRPO가 단일 2D custom simulation에만 맞춘 방법이라는 비판을 줄인다.

## P3 장기 확장

### 17. 고충실도 또는 실물 검증

실행 계획:

- ROS2/Gazebo, PX4 SITL, 또는 간단한 다중 로봇/드론 실험을 검토한다.
- 현실적 actuator limit, sensing noise, communication constraints를 포함한다.

목표:

- RA-L, Swarm Intelligence, Robotics and Autonomous Systems 등 상향 저널 도전 가능성을 높인다.

### 18. 공개 코드 및 재현성 패키징

실행 계획:

- 학습 스크립트, config, seed, run_id, plotting script를 정리한다.
- 대표 checkpoint와 figure generation script를 문서화한다.
- 실험 재현 README를 추가한다.

목표:

- Engineering Applications of Artificial Intelligence, IEEE Access 등에서 요구하는 재현성을 강화한다.

## 카테고리별 실행 순서

### 1단계: 원고 정합성 패치

대상:

- Laplacian 표현 축소
- Signal Degradation 정의 수정
- reward/loss/기호/leader reward 수식 정리
- M²GRPO 정의 재검증
- N=3,5,7 해석 수정
- placeholder, 깨진 문자, summary page 정리

예상 산출물:

- `docs/paper-en/main.tex` 수정
- `docs/paper-ko/main.tex` 수정
- PDF 재컴파일

### 2단계: 결과 표·그림 재정리

대상:

- best/final 동시 보고
- 표준편차 추가
- PASS를 보조 지표로 이동
- absolute formation error 추가
- drift gap 명시
- Signal Degradation 그림에 advantage variance 또는 gradient norm 추가 가능성 검토

예상 산출물:

- 수정된 result tables
- 수정된 `fig_sd`, `fig_curves`, `fig_nsize`

### 3단계: 국내 학회 제출용 최소 재실험

대상:

- 동일 조건 비교 또는 비교 표현 제한
- N=5 MAPPO/M²GRPO/NRPO/NRPO+KL 재정리
- KL ablation best/final 정리

예상 산출물:

- 국내 학회 제출용 clean result package
- limitations에 남은 약점 명시

### 4단계: 저널 확장 실험

대상:

- 5~10 seeds
- fixed agent count, varying degree topology experiment
- step reward vs return-to-go 2x2 ablation
- 추가 formation/task/noise/delay 실험
- Signal Degradation 수학 분석 강화

예상 산출물:

- Robotics and Autonomous Systems, JIRS, IEEE Access 수준으로 확장 가능한 원고

## 투고 전략

### 국내 학회

Go 조건:

- P0 항목 완료
- P1 중 결과 보고 방식과 최소 Signal Degradation 근거 강화 완료
- 비교가 불공정한 부분은 재실험 또는 제한적 표현으로 해결

보류 조건:

- NRPO만 best checkpoint를 쓰는 비교가 남아 있음
- Laplacian equivalence나 robustness claim이 과장된 채 남아 있음
- reward/loss 식 불일치가 남아 있음

### 국제 저널

현실적 목표:

- P0/P1 완료 후: IEEE Access, Journal of Intelligent & Robotic Systems 검토 가능
- P2 상당 부분 완료 후: Robotics and Autonomous Systems 도전 가능
- P3 실물/고충실도 검증과 이론 강화 후: RA-L, Swarm Intelligence 도전 가능

## 최종 체크리스트

### 제출 전 반드시 할 것

- [ ] MAPPO, M²GRPO, NRPO의 step budget과 평가 기준을 통일하거나 비교 표현을 제한한다.
- [ ] NRPO만 best checkpoint를 쓰는 방식 또는 문장을 수정한다.
- [ ] Laplacian equivalence 주장을 numerator에 한정한다.
- [ ] Signal Degradation을 noise amplification 원리로 설명한다.
- [ ] reward 식의 `lambda_3` 불일치를 수정한다.
- [ ] PPO 및 KL loss 부호를 구현과 맞춘다.
- [ ] 전체 agent 수 `N_a`와 neighbor 수 `d_i`를 구분한다.
- [ ] leader reward 수식을 명시한다.
- [ ] M²GRPO group definition을 원문·코드 기준으로 재확인한다.
- [ ] N=3,5,7 실험을 neighborhood-size scan으로 단정하지 않는다.
- [ ] placeholder 저자·소속, 깨진 문자, 중복 summary를 정리한다.

### 가능하면 추가할 것

- [ ] 결과에 표준편차를 추가한다.
- [ ] best와 final 성능을 동시에 보고한다.
- [ ] advantage variance 또는 gradient norm 그림을 추가한다.
- [ ] 초기·최종 formation error의 절대값을 제시한다.
- [ ] 한 가지 다른 formation 형태를 추가한다.
- [ ] 관련 연구를 20편 전후로 확장한다.

### 국내 학회 단계에서 없어도 되는 것

- [ ] 실제 드론 또는 로봇 실험
- [ ] 10개 이상의 seed
- [ ] 3차원 군집 비행
- [ ] 통신 지연·패킷 손실 전체 실험
- [ ] Fiedler eigenvalue 기반 수렴 증명
- [ ] 다수 공개 MARL benchmark
- [ ] 국제 저널 수준의 대규모 hyperparameter search

