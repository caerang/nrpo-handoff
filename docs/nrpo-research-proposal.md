# NRPO Research Proposal — 2-Month Plan

> **목적**: M²GRPO를 baseline으로 삼아 GRPO + swarm formation을 주제로 2개월(8주) 안에 완성 가능한 논문 거리 연구 주제 제안 + 연구 계획.
>
> **사용자 맥락**: ML 재학습자, 학부 수학 가물가물, 코드/시뮬은 별도 디렉토리 사용 가능.
>
> **선행 자료**: `m2grpo-paper-deep-dive.md` (M²GRPO 약점 5개 도출), `grpo-swarm-research-prospect.md` (Angle 1-4 평가).

---

## 한 줄 제안

> **NRPO: Neighbor-Relative Policy Optimization for Swarm Formation Control** — group을 "공간적으로 가까운 이웃 에이전트"로 재정의하고 baseline을 step-level spatial neighborhood로 계산함으로써 M²GRPO의 두 한계 (per-agent self-baseline + episode-level credit)를 동시에 푸는 GRPO 변종.

### 부제 후보

- "From self-baseline to neighbor-baseline: a graph-aware GRPO for cooperative swarm formation"
- "Step-level group-relative advantage estimation in swarm reinforcement learning"

---

## 1. 핵심 아이디어 — 수식 한 줄로

### M²GRPO (기존)

같은 에이전트의 G개 병렬 환경 trajectory를 그룹으로:

$$A^i_j = \frac{R^i_j - \bar{R}^i}{\mathrm{Std}_i(R) + \epsilon}$$

- 그룹 = "에이전트 $i$의 G개 환경"
- Episode-level (시간 $t$ 의존 X)
- 본질적으로 **single-agent REINFORCE-with-baseline의 multi-env 버전** — multi-agent credit이 분리되지 않고 환경 stochasticity에 흡수됨

### NRPO (제안)

같은 환경 같은 step에서 **공간 이웃**을 그룹으로:

$$\boxed{
A^i_{j,t} = \frac{r^i_{j,t} - \mu^{\mathcal{N}(i)}_{j,t}}{\sigma^{\mathcal{N}(i)}_{j,t} + \epsilon}
}$$

기호:
- $\mathcal{N}(i)$: 에이전트 $i$의 이웃 집합 (k-NN, communication graph, 또는 formation role-based)
- $\mu^{\mathcal{N}(i)}_{j,t} = \frac{1}{|\mathcal{N}(i)|}\sum_{k \in \mathcal{N}(i)} r^k_{j,t}$: step $t$에서 이웃들의 즉시 보상 평균
- $\sigma^{\mathcal{N}(i)}_{j,t}$: 같은 step·이웃 집합의 보상 표준편차

### 왜 이게 자연스러운가 (key insight)

그래프 라플라시안 $L = D - A$의 consensus 동역학 $\dot{x} = -Lx$가 결국 "내 상태 − 이웃 평균"을 줄이는 방향이다. **NRPO의 baseline ($r^i - \mu^{\mathcal{N}(i)}$) 은 정확히 이 동역학의 RL 버전**이다. 즉 swarm formation 도메인의 30년 된 control-theoretic 공식과 GRPO의 z-score baseline이 같은 수학 구조를 공유한다는 사실이 이 알고리즘의 motivation을 만든다. 이게 단순 "PPO를 GRPO로 갈아끼움"이 아닌 algorithmic novelty가 된다.

---

## 2. M²GRPO 약점과의 1:1 매칭

| M²GRPO 약점 (deep-dive §6.2) | NRPO가 해결하는 방식 |
|------------------------------|---------------------|
| **(2) 그룹 = 한 에이전트의 G trajectory** → multi-agent credit이 환경 noise에 묻힘 | 그룹 = 이웃 에이전트들. **다른 에이전트의 보상이 명시적 baseline** → cross-agent credit이 직접 분리 |
| **(4) Episode-level advantage** → 좋은 trajectory의 나쁜 step도 강화 | Step-level z-score → step별 정밀 credit |
| **(5) 2D / 작은 N 한정** → scalability 미입증 | 이웃 그래프는 N에 sparse → N-scalability가 자연스럽게 좋음 (가설, 검증 필요) |
| **(3) KL 정규화 부재** | NRPO에 KL-to-reference 항 추가하는 것을 ablation으로 검증 — additional contribution |

다섯 가지 약점 중 (1) Mamba/GRPO 혼재와 (6) 재현성은 직접 풀지 않지만, NRPO의 baseline 비교에서 vanilla MLP backbone을 함께 두면 (1)도 부분 해소됨.

---

## 3. 8주 연구 계획 (주간)

> 사용자 환경 가정: PettingZoo + Stable-Baselines3 또는 RLlib. 단일 GPU 워크스테이션. 사용자가 첫 2주 내에 ML 코드 베이스 친화도를 끌어올림.

### Week 1 — 환경 셋업 + Sanity check

- **목표**: PettingZoo MPE의 `simple_spread` 또는 자체 작성 V-formation 환경에서 vanilla MAPPO baseline이 학습되는 것 확인.
- **산출물**: 환경 코드, MAPPO 학습 곡선 (성공률 ≥ 0.5 도달 확인).
- **위험**: 환경 셋업이 길어지면 1주 더 buffer. Week 2에 finish.
- **체크포인트**: 7일차에 MAPPO 학습 안 되면 코드 베이스 변경 (RLlib → CleanRL 등).

### Week 2 — M²GRPO baseline 재현

- **목표**: M²GRPO 알고리즘을 같은 환경에 적용. 코드 미공개이므로 deep-dive 문서의 Algorithm 1을 직접 구현.
- **산출물**: M²GRPO baseline 학습 곡선. MAPPO와의 비교 (우열은 이 단계에서 결론짓지 않음).
- **체크포인트**: M²GRPO가 MAPPO보다 약간 나은가, 비슷한가 정도면 OK. 큰 차이 없어도 baseline으로 활용 가능.

### Week 3 — NRPO 핵심 구현

- **목표**: 식 $A^i_{j,t} = (r^i_{j,t} - \mu^{\mathcal{N}(i)}_{j,t}) / (\sigma^{\mathcal{N}(i)}_{j,t} + \epsilon)$ 구현.
- **이웃 정의 v1**: k-nearest neighbors ($k = 3$ 고정).
- **산출물**: NRPO 구현 + N=3 V-formation에서 학습 곡선.
- **체크포인트**: NRPO가 vanilla MAPPO보다 sample-efficient한가? 이게 안 되면 Plan B로 전환 신호.

### Week 4 — 첫 결과 정리 + 본 실험 셋업

- **목표**: N=3에서 NRPO vs M²GRPO vs MAPPO 1차 비교 (10 seeds).
- **산출물**: 첫 학습 곡선 plot. NRPO의 우위 또는 비슷함 또는 열위 판정.
- **본 실험 환경 셋업**: N=3, 5, 7로 확장한 환경, OOD evaluation (학습 N=3 → 테스트 N=5).

### Week 5 — 본 실험 1: Scalability + Sample Efficiency

- **N 변화 실험**: N=3, 5, 7에서 NRPO/M²GRPO/MAPPO 비교 (10 seeds).
- **OOD generalization**: N=3에서 학습 → N=5, N=7에서 zero-shot evaluation.
- **산출물**: 4개 main figure (학습 곡선 × 3 N + OOD plot).

### Week 6 — 본 실험 2: Ablation

- **Ablation 1**: 이웃 정의 (k-NN vs full graph vs role-based).
- **Ablation 2**: Step-level vs episode-level (제안의 또 한 축 검증).
- **Ablation 3**: KL-to-reference 항 유무.
- **Ablation 4** (시간 되면): MLP vs Mamba backbone (M²GRPO와의 cross-grid).

### Week 7 — 분석, 시각화, 추가 실험

- **Failure case 분석**: NRPO가 약한 시나리오 정직하게 보고.
- **그래프 라플라시안 spectral 분석**: 학습 후 이웃 그래프의 connectivity와 성능 상관.
- **시각화**: trajectory 시각화 (formation 학습 진행).
- **Buffer**: 부족했던 실험 보충.

### Week 8 — 논문 작성

- **arXiv preprint**: 8-10 페이지 기준.
- **목표 venue**: ICRA 2027 (2026.09 deadline) 또는 IROS 2027, NeurIPS 2027 workshop. arXiv 우선 게시 → first-mover advantage.

---

## 4. 예상 결과 시나리오 + Plan B

### Best case (확률 ~30%)

NRPO가 M²GRPO 대비 sample efficiency 30%+ 개선, OOD generalization (N=3 → N=5) 명확한 우위.
→ 정식 conference paper (ICRA/IROS/AAMAS) 가능.

### Mid case (확률 ~50%)

NRPO가 비슷한 성능 + 일부 setting에서 우위 (특히 큰 N) + 더 안정적인 학습 곡선.
→ Workshop paper 또는 RAL letter 가능. arXiv preprint로 우선 publish.

### Worst case (확률 ~20%)

NRPO가 의미 있는 우위 못 보임. M²GRPO와 비슷하거나 약간 열위.
→ **Plan B로 전환**: Angle 2 (benchmark) 논문으로 재포지셔닝. M²GRPO/NRPO/MAPPO/MADDPG/Independent PPO를 같은 swarm formation 벤치마크에 체계적 비교 + "어떤 group 정의가 어느 task에 좋은가"의 분석 보고서. IEEE Access급 journal 또는 workshop.

세 시나리오 모두 publishable — **이게 이 주제의 안전성**.

---

## 5. 논문 Outline 초안

```
Title: NRPO: Neighbor-Relative Policy Optimization for Swarm Formation Control

1. Introduction
   - Swarm formation as cooperative MARL problem
   - GRPO의 LLM 성공과 multi-agent 확장 흐름 (MAGRPO, M²GRPO)
   - M²GRPO의 두 한계: per-agent self-baseline + episode-level credit
   - Contribution: (a) NRPO 제안, (b) graph-laplacian과의 연결, (c) formation 벤치마크

2. Related Work
   - MARL: MAPPO, MADDPG, COMA
   - GRPO and multi-agent extensions: M²GRPO, MAGRPO, GiGPO
   - Swarm formation control: Reynolds, Olfati-Saber consensus, learning-based

3. Background
   - MDP, Dec-POMDP, CTDE
   - GRPO objective recap
   - Graph Laplacian and consensus

4. NRPO Algorithm
   - 4.1 Neighbor-relative advantage 정의
   - 4.2 그래프 라플라시안과의 연결 (proposition: NRPO baseline는 1-hop 라플라시안 평균과 동치)
   - 4.3 Step-level credit
   - 4.4 KL regularization (선택적)
   - 4.5 Algorithm pseudocode

5. Experiments
   - 5.1 Setup: V-formation, N=3,5,7
   - 5.2 Main results (sample efficiency, asymptotic performance)
   - 5.3 OOD generalization (N transfer)
   - 5.4 Ablations
   - 5.5 Failure cases

6. Discussion
   - When NRPO works / doesn't
   - Connection to consensus dynamics

7. Conclusion + Future Work
```

대략 8 페이지 (2-column conference 기준).

---

## 6. 핵심 가설 (실험으로 검증할 것) 3개

이 가설 세 개가 위계로 세워져 있어 결과가 어떻게 나오든 "어떤 가설이 참/거짓인가"의 형태로 보고 가능 — **실패도 contribution이 됨**.

**H1**: 같은 step에서 공간 이웃을 baseline으로 쓰면 M²GRPO의 self-baseline보다 sample efficiency가 좋다.
- 검증: N=3,5,7에서 학습 곡선, $X$% 성공률 도달 sample 수.

**H2**: Step-level group-relative advantage가 episode-level보다 long-horizon formation task에서 좋다.
- 검증: T=50, 100, 200에서 비교. T가 길수록 NRPO가 더 유리해야 함.

**H3**: NRPO는 이웃 그래프의 spectral connectivity (Fiedler value)와 학습 속도가 양의 상관을 가진다.
- 검증: 다양한 그래프 토폴로지에서 학습 속도 측정.

---

## 7. 위험 요인 + 완화

| 위험 | 영향 | 완화 |
|------|------|------|
| M²GRPO 재현 어려움 (코드 미공개) | High | Week 2에 1주 buffer. 재현 안 되면 deep-dive 문서의 hyperparameter 그대로 사용, baseline 비교를 약간 felting. |
| 시뮬 환경에서 어떤 알고리즘도 수렴 안 함 | High | Week 1에 MAPPO sanity check 통과해야 진행. 안 통과하면 reward shaping부터 재설계. |
| NRPO 효과 없음 | Medium | Plan B (benchmark paper)로 전환 |
| GPU 시간 부족 | Medium | 작은 환경부터, seeds 줄여 시작 (3 seeds → 10 seeds 점진 확대) |
| 동시 작업 등장 (누군가 비슷한 아이디어 publish) | Low-Medium | arXiv preprint 우선 (Week 8 끝에) → first-mover advantage |

---

## 8. 다음 단계 (이번 주 안에 결정)

1. **시뮬 환경 결정**: PettingZoo MPE / 자체 작성 / Isaac Lab 중 무엇? (PettingZoo 권장 — setup 빠름)
2. **GPU/컴퓨트 준비**: 단일 GPU면 충분하나 8주 동안 안정 사용 가능한지 점검.
3. **환경 셋업 시작 (Week 1 시작)**: 결정 후 즉시.
