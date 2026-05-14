# GRPO ↔ Swarm Formation 연결 지점 + 논문거리 평가

> 사용자 질문: "GRPO를 swarm formation에 적용한다고 했을 때, swarm formation과 어떤 점에 연결을 할 수 있어? 그 주제가 논문거리가 되는 건가?"
>
> 작성 맥락: 이전 세션의 `grpo-multiagent-survey.md` (연구 갭 확인) + `m2grpo-paper-deep-dive.md` (M²GRPO의 critical findings)를 토대로 작성한 연구 가능성 평가.

---

## 한 줄 결론

**그렇다 — 단, "단순 적용"은 논문이 안 되고, group의 재정의 / spatial 통합 / hierarchical 변형 같은 algorithmic angle을 잡아야 강한 논문이 된다.**

---

## A. GRPO ↔ Swarm Formation의 7가지 연결 지점

### 1. "Group"의 두 의미 — 가장 핵심

GRPO 원조의 group은 **같은 prompt에 대한 G개 응답**. M²GRPO도 자세히 보면 group은 **한 agent의 G개 parallel-environment trajectories** — N개 agent로 구성된 swarm 그룹이 아님 (직전 deep-dive 분석에서 확인).

→ **Swarm formation에서 group을 무엇으로 정의할 것인가**가 자체로 연구 질문:

- (a) 같은 시나리오의 G개 시뮬 trajectory (GRPO 원조 방식, single-agent 적용)
- (b) Swarm 자체의 N개 에이전트 (multi-agent 단위)
- (c) Spatial neighbors — 그래프 라플라시안의 이웃 정의를 활용한 동적 group
- (d) Hierarchical (leader 그룹 + follower 그룹 분리, M-GRPO 영감)

이 중 어느 것을 택하느냐에 따라 알고리즘 모양이 완전히 달라진다.

### 2. Group-relative advantage ↔ 분산 일관성 (Consensus)

Swarm에서 자연스러운 baseline은 "이웃들의 평균 행동/상태". 이게 consensus 알고리즘의 핵심.

$$A_i = \frac{r_i - \mathrm{mean}(\text{이웃의 } r)}{\mathrm{std}(\text{이웃의 } r)}$$

이런 형태는 **그래프 라플라시안과 GRPO baseline의 자연스러운 결합** — 양쪽 다 "이웃 평균에서의 편차"라는 같은 수학 구조. 이 일치는 우연이 아니며 연구 거리가 된다.

### 3. Multi-objective Reward의 group-relative 안정화

Formation control의 reward는 보통 다음 항목의 가중합:
- 형성 오차 $r_{\text{form}}$ (목표 형태와의 거리)
- 충돌 회피 $r_{\text{coll}}$ (음의 큰 값)
- 목표 도달 $r_{\text{goal}}$
- 에너지 효율 $r_{\text{energy}}$

scalarize 시 가중치 튜닝이 매우 민감.

**GRPO의 z-score 정규화가 이런 multi-component reward의 스케일 차이를 자동 안정화**할 수 있는지는 검증되지 않음. 이건 GRPO 적용이 단순 baseline 대체를 넘어 **추가 가치**를 만드는 지점.

### 4. Critic-free의 swarm-specific 이점

LLM RL에서 critic 제거의 동기는 메모리 절감 (actor가 거대하므로). Swarm에서는 actor가 작은 정책망이라 critic 비용이 LLM만큼 부담스럽지 않음 → 표면적으로는 GRPO의 이점이 약해 보임.

**그러나** swarm에서는 다음이 critic 없는 GRPO에 유리:

- 시뮬레이션이 LLM 추론보다 훨씬 빠름 → G개 sample 비용이 거의 무료
- Multi-agent에서 centralized critic이 N에 따라 폭발 (CTDE의 알려진 한계) — GRPO는 critic 자체가 없어 N-scalability가 자연스러움
- Heterogeneous swarm에서 각 agent별 critic 학습이 data-hungry — group-relative는 그 문제 회피

**즉 swarm에서는 GRPO의 매력 포인트가 LLM과 다른 이유로 작동한다.** 이건 motivation paragraph 자체가 된다.

### 5. CTDE에 GRPO를 끼워 넣기

MAGRPO/M²GRPO의 핵심 정신: **centralized group-relative advantage 계산 + decentralized 정책 실행.** Swarm formation의 표준 패러다임이 정확히 CTDE이므로 사상적 정합성 ↑.

→ "MAPPO의 centralized critic을 GRPO의 group baseline으로 대체했을 때, formation control task에서 어떤 성능/sample efficiency 차이가 있는가"는 직접 실험 가능한 명제.

### 6. Hierarchical / Leader-follower와 M-GRPO 연결

Leader-follower formation은 본질적으로 hierarchical. M-GRPO (planner + sub-agent)의 양 레벨 group-relative advantage 아이디어가 그대로 leader-follower에 매핑:

- **Leader policy의 group**: G개 leader trajectory
- **Follower policy의 group**: 같은 leader 결정 하의 G개 follower 응답

이 매핑은 직접적이고 깔끔. 알고리즘 청사진이 거의 무료로 만들어짐.

### 7. 분포 외 일반화 (Out-of-distribution generalization)

Formation 연구의 주요 평가 축:

- $N=3$에서 학습한 정책이 $N=7$에서 작동하는가?
- V-formation에서 학습한 정책이 diamond에서 작동하는가?

**GRPO의 group-relative normalization이 absolute reward scale에 robust**하므로, formation 크기/형태 변화에 PPO보다 transfer가 좋을 수 있다는 가설은 검증할 가치가 있음.

---

## B. 이게 논문거리가 되는가?

**짧은 답: 그렇다, 단 angle 선택이 결정적.**

### 긍정 신호

- **연구 갭이 정량적으로 확인됨**: 직전 조사에서 "GRPO formation control" 키워드 매칭 0건. M²GRPO 한 편이 가장 가까운데 그조차 underwater pursuit (formation 아님).
- **잘 정의된 task**: Formation control은 30년 역사의 표준 벤치마크 (leader-follower, V-formation, consensus). Reproducible 실험 가능.
- **명확한 baseline**: MAPPO, MADDPG, M²GRPO. 비교 대상 부족 문제 없음.
- **Active 연구 흐름의 끝부분**: GRPO가 LLM에서 폭발 → swarm robotics는 자연스러운 다음 응용. 1-2년 안에 누군가 할 가능성 ↑ — **사용자가 빨리 진입할수록 first-mover advantage**.

### 위험 / 도전

- **"단순 적용"의 함정**: PPO를 GRPO로 갈아 끼우고 formation 환경에서 돌리기만 하면 reviewer가 "incremental"로 reject. Novelty 약함.
- **M²GRPO 등 동시기 작업**: 2026년 들어 multi-agent GRPO 변종이 거의 매달 나옴. 비슷한 아이디어가 1-2달 차이로 등장할 위험.
- **Sample 효율 vs 절대 성능 trade-off**: GRPO가 PPO보다 sample efficient하지 않을 수도 있음 (G배 inference). 이게 swarm에서 더 큰 문제로 드러날 가능성.
- **Pass@K vs Maj@K 한계 답습**: DeepSeekMath self-criticism — RL이 분포 안정화일 뿐 능력 향상 아님 — 이 한계가 swarm에 그대로 옮겨갈 수 있음.

### 강한 논문이 되려면 — Angle 선택 (추천 강도 순)

#### Angle 1 (가장 추천): Algorithmic contribution + 강한 실험

> "우리는 swarm formation에 직접 적용 가능한 **Spatial-GRPO** (또는 **Formation-GRPO**)를 제안한다."

핵심은 **§A의 1번 "group의 정의"를 swarm-native하게 재정의**한 것 — 단순히 PPO를 GRPO로 바꾼 것이 아니라, group을 spatial neighborhood / formation role / hierarchical level로 정의해 baseline을 그래프 라플라시안과 통합. 이게 algorithmic novelty.

벤치마크: leader-follower, V-formation, consensus, dynamic re-formation.
Baselines: MAPPO, MADDPG, vanilla GRPO, M²GRPO 변형.
평가: sample efficiency + N-scalability + sim-to-real (소형 드론 군집).

**Venue**: ICRA, IROS, AAMAS, NeurIPS workshop on RL.

#### Angle 2: Empirical / Benchmark contribution

> "Multi-agent GRPO 변종들의 **swarm formation 첫 체계적 평가**."

MAGRPO/M²GRPO/CGRPA 등을 같은 swarm 벤치마크에 올려 비교. 알고리즘 자체보다 **벤치마크와 분석이 contribution**. 약하지만 누군가는 해야 할 일이라 reject하기 어려움.

**Venue**: 워크숍 또는 IEEE Access급 journal.

#### Angle 3: Theoretical contribution

DeepSeekMath의 unified gradient paradigm (Eq. 5)을 multi-agent로 일반화.

> "MAPPO/MADDPG/MAGRPO/M²GRPO/(우리 제안)을 single gradient framework으로 통합."

어렵지만 한 번 잘 만들면 인용 많이 받음.

**Venue**: ICLR, NeurIPS, JMLR.

#### Angle 4 (피하기): Application-only

> "GRPO를 드론 군집에 적용"

만으로는 부족. Reviewer가 "왜 GRPO가 PPO/MAPPO보다 좋은지" 물었을 때 답이 "더 잘 됐다"뿐이면 reject. Application-only는 IEEE Robotics/MDPI 같은 응용 venue에서만 가능.

---

## C. 권장 다음 단계 (시간 순서)

만약 본격 연구로 가신다면:

| 단계 | 기간 | 무엇을 |
|------|-----|-------|
| 1. **Sanity check** | 2주 | M²GRPO를 그대로 formation control task에서 baseline으로 돌려보기. 작동하는지 먼저 확인. |
| 2. **변종 시제품** | 2-4주 | Angle 1의 "spatial group" 또는 "hierarchical group" 변종 1개를 구현 + 작은 환경 (3-5 agent V-formation)에서 vanilla GRPO 대비 측정. |
| 3a. **수치가 의미 있게 좋으면** | — | 본격 연구로 확장 + workshop paper 목표. |
| 3b. **수치가 평이하면** | — | Angle 2 (benchmark 논문)로 전환. |

첫 단계의 비용은 낮음 (1-2주). 결과에 따라 갈래 결정 가능. **본격 진행 전에 sanity check 단계를 권장**.

---

## D. 핵심 메시지 요약

1. **연결 지점은 풍부**하다 (7개). 특히 "group의 재정의"가 가장 깊고 algorithmic novelty의 출발점.
2. **연구 갭이 명확**하다 — 2026.04 시점 swarm-formation에 GRPO 직접 적용 검증 논문은 사실상 없음.
3. **단순 적용은 incremental**로 reject. **Angle 1 (algorithmic + spatial group 재정의)**가 가장 강한 길.
4. **Sanity check (2주)** 후 갈래 결정. 비용 낮음, 의사결정 명확.
5. **First-mover advantage 가치 있음** — 1-2년 내 동시 작업 등장 가능성 높음.

---

## E. "Group 정의" 4가지 선택지별 연구 질문 및 평가

> §A.1에서 제시된 group 정의 후보 (a)–(d) 각각에 대해 **핵심 연구 질문**을 도출하고 5개 차원에서 평가한다.

**평가 기준**

| 차원 | 설명 |
|------|------|
| **신규성** | 기존 GRPO / MARL 문헌 대비 얼마나 새로운가 |
| **명제 명확성** | 실험으로 검증 가능한 가설인가 |
| **구현 난이도** | Week-scale 구현 가능 여부 (★ 많을수록 쉬움) |
| **파급력** | 결과가 유의미하다면 학계 기여도 |
| **리스크** | 결과가 평이해도 논문이 살아남는가 |

---

### (a) G개 시뮬 trajectory — GRPO 원조 방식의 직접 적용

**Group 정의**: 단일 에이전트에 대해 같은 시나리오를 G번 시뮬레이션한 trajectory 묶음. Multi-agent이면 각 에이전트별로 독립 GRPO.

**연구 질문**
> GRPO의 원조 group-relative 정규화(같은 시나리오·동일 에이전트의 G개 trajectory 간 상대 advantage)를 formation control에 직접 적용했을 때, **multi-component reward**(형성 오차, 충돌 회피, 목표 도달)의 스케일 차이가 PPO보다 효과적으로 안정화되는가? 그리고 에이전트 수 N이 증가할 때 sample 요구량이 $O(N \cdot G)$로 선형 증가하는 특성이 **N-scalability 이점**으로 작동하는가?

**평가**

| 차원 | 등급 | 근거 |
|------|------|------|
| 신규성 | ★★☆☆☆ | GRPO를 도메인만 바꿔 적용 — algorithmic 변형 없음. Novelty는 "formation에 처음 써봤다"에 그침 |
| 명제 명확성 | ★★★★☆ | PPO 대비 비교 실험이 명확히 설계 가능. Reward variance 측정으로 안정화 여부 수치화 가능 |
| 구현 난이도 | ★★★★★ | 가장 단순. PettingZoo + 기존 GRPO 코드 직결 연결 가능 |
| 파급력 | ★★☆☆☆ | "단순 적용" 결과는 Reviewer가 incremental로 볼 위험. 단독 논문 근거 약함 |
| 리스크 | ★★☆☆☆ | 수치가 평이하면 논문 narrative 없음. PPO보다 나쁘게 나오면 기각 불가능한 negative result |

**소결**: 단독 논문보다 **Angle 2 (benchmark)** 혹은 다른 angle의 **ablation baseline**으로 적합. NRPO 실험에서 "vanilla GRPO" 비교군으로 먼저 구현하는 것을 권장한다.

---

### (b) Swarm 자체의 N개 에이전트 — Inter-agent relative advantage

**Group 정의**: 매 episode마다 동일 swarm의 N개 에이전트를 하나의 group으로 묶어, 에이전트 간 reward 상대 비교로 advantage를 계산.

**연구 질문**
> Swarm 내 N개 에이전트를 GRPO의 group으로 정의하여 에이전트 간 상대 보상 우위

$$A_i = \frac{r_i - \bar{r}_{\text{swarm}}}{\sigma_{\text{swarm}}}$$

를 policy gradient 신호로 사용했을 때, 이 **inter-agent competition 압력**이 개별 에이전트의 formation 기여를 차별화하여 free-rider 현상을 억제하고, 결과적으로 formation alignment 성능이 MAPPO(centralized critic)나 단순 GRPO(a)보다 향상되는가?

**평가**

| 차원 | 등급 | 근거 |
|------|------|------|
| 신규성 | ★★★★☆ | "에이전트를 group으로" 관점은 GRPO 문헌에서 미탐색. Free-rider 억제 프레임은 MARL의 오래된 문제에 새 각도 |
| 명제 명확성 | ★★★☆☆ | Free-rider 측정 지표 별도 정의 필요 (contribution entropy, 에이전트 간 reward 분산 등). 명제 구체화 작업 요 |
| 구현 난이도 | ★★★☆☆ | N이 매 episode 고정이어야 advantage 계산 안정. 동적 N 처리 로직 및 normalization 예외 처리 필요 |
| 파급력 | ★★★★☆ | 성공 시 MARL credit assignment 문제의 새 접근으로 인용 가치 있음. AAMAS/NeurIPS MARL workshop 수준 |
| 리스크 | ★★★☆☆ | N=3~5 소규모에서는 통계적 노이즈 과대. N이 커지면 homogenization collapse (모두 swarm 평균화) 위험 |

**소결**: **가장 창의적이지만 검증 불확실성이 높다.** 이론적 분석(N 증가 시 분산 붕괴 여부, convergence 보장 조건)을 선행한 후 실험 진행 권장. 이론이 정리되면 NRPO의 병렬 contribution으로 발전 가능.

---

### (c) Spatial neighbors — Graph Laplacian 기반 동적 group (NRPO)

**Group 정의**: 에이전트 $i$의 group = 거리 기반 그래프에서 $i$의 이웃 $\mathcal{N}(i)$. Group baseline = 이웃의 step-level 평균 보상. 동적 그래프이므로 group 구성이 매 timestep 변경될 수 있음.

**연구 질문**
> 공간적 이웃을 동적 group으로 정의하고 Graph Laplacian 기반 relative advantage

$$A_i^t = \frac{r_i^t - \bar{r}_{\mathcal{N}(i)}^t}{\sigma_{\mathcal{N}(i)}^t}$$

를 policy gradient에 사용하는 **NRPO (Neighbor-Relative Policy Optimization)**가, 정적 group 방식((a) 단일에이전트 GRPO, M²GRPO)이나 centralized critic 방식(MAPPO)보다 다음 세 가설에서 유의미하게 우수한가?
>
> - **H1 (Formation alignment)**: V-formation / leader-follower에서 더 낮은 steady-state 오차
> - **H2 (N-scalability)**: 훈련 시 $N=4$ → 테스트 시 $N=8$에서도 성능 저하 ≤ 15%
> - **H3 (Multi-reward stability)**: 다중 보상 항 간 스케일 불일치(충돌 회피 $\gg$ 에너지 효율) 상황에서 학습 발산 없음

**평가**

| 차원 | 등급 | 근거 |
|------|------|------|
| 신규성 | ★★★★★ | Graph Laplacian과 GRPO baseline의 수학적 동치를 algorithmic lever로 활용 — 이 결합은 문헌에 전례 없음 |
| 명제 명확성 | ★★★★★ | H1–H3이 이미 수치 검증 가능한 가설로 명세됨. 실험 설계가 자명하고 partial success도 논문 성립 |
| 구현 난이도 | ★★★☆☆ | 동적 그래프 관리 + step-level 이웃 통계 계산 필요. PettingZoo wrapping 2–3주 예상 |
| 파급력 | ★★★★★ | 이론(그래프 이론 + RL) + 실험(swarm) 결합. ICRA/AAMAS 수준, 확장 시 NeurIPS/ICLR |
| 리스크 | ★★★★☆ | H1–H3 중 하나라도 유의미하면 논문 성립. 전부 실패해도 "왜 실패했는가"의 분석 논문 가능 |

**소결**: **현재 연구의 핵심 경로 (Angle 1 직결).** NRPO proposal (`nrpo-research-proposal.md`)이 이미 작성되어 있어 구현 준비 상태가 가장 앞서 있다. Week 1 (PettingZoo + MAPPO sanity check) 즉시 착수 가능.

---

### (d) Hierarchical — Leader/Follower 계층별 독립 group (H-GRPO)

**Group 정의**: Formation의 계층 구조를 반영하여 leader group과 follower group을 분리. 각 계층별로 독립적인 group-relative advantage를 계산. Leader의 group = G개 leader trajectory, follower의 group = 동일 leader 결정 하의 G개 follower trajectory.

**연구 질문**
> Leader-follower formation에서 계층별로 독립적인 group-relative advantage를 계산하는 **Hierarchical GRPO (H-GRPO)**가, 단일 group 방식((a), (b), (c))이나 MAPPO 대비 **leader-follower 목표 충돌** — leader의 최적 경로 탐색 vs. follower의 형태 유지 — 을 완화하고, hierarchical formation task에서의 **역할별 전문화 (role specialization)** 가 더 빠르게 수렴하는가?

**평가**

| 차원 | 등급 | 근거 |
|------|------|------|
| 신규성 | ★★★★☆ | M-GRPO의 hierarchical 아이디어를 swarm robotics에 최초 적용. 계층별 advantage 분리는 MARL credit assignment의 새 각도 |
| 명제 명확성 | ★★★★☆ | "역할 전문화" 수치화(leader-follower 행동 분산, 수렴 속도, reward decomposition) 정의 필요하지만 설계 가능 |
| 구현 난이도 | ★★★☆☆ | 두 정책망 + 두 group advantage 계산 파이프라인. M-GRPO 코드 참조 가능. Curriculum 설계 필요 |
| 파급력 | ★★★★☆ | Leader-follower는 가장 실용적 swarm 패턴(드론 군집, 군집 로봇). 응용 논문까지 자연 확장 가능 |
| 리스크 | ★★★☆☆ | Hierarchical 구조 설계가 task-specific일 위험. "왜 leader/follower 비율이 그 값인가"에 대한 sensitivity 분석 요구 가능 |

**소결**: **(c) NRPO와 보완 관계.** V-formation / 범용 swarm consensus에는 (c), leader-follower / 계층적 군집에는 (d)가 더 자연스러운 fit. **NRPO 구현 후 확장 Angle**로 적합하며 단일 논문에 두 변형을 함께 다루는 것도 가능.

---

### 종합 비교

| 선택지 | 연구 질문 핵심 | 신규성 | 명제 명확성 | 구현 난이도 | 파급력 | 리스크 | 추천 용도 |
|--------|--------------|:---:|:---:|:---:|:---:|:---:|-----------|
| **(a)** G개 trajectory | Multi-reward 안정화 + N-scalability | ★★☆ | ★★★★ | ★★★★★ | ★★☆ | ★★☆ | Ablation baseline |
| **(b)** N개 에이전트 | Inter-agent competition → free-rider 억제 | ★★★★ | ★★★ | ★★★ | ★★★★ | ★★★ | 이론 분석 선행 후 실험 |
| **(c)** Spatial neighbors | NRPO: H1–H3 검증 | ★★★★★ | ★★★★★ | ★★★ | ★★★★★ | ★★★★ | **메인 연구 경로** |
| **(d)** Hierarchical | H-GRPO: 역할 전문화 수렴 | ★★★★ | ★★★★ | ★★★ | ★★★★ | ★★★ | NRPO 이후 확장 |

**최우선 추천 순서**: **(c) 먼저 구현 → (d) 확장**, (a)를 ablation baseline으로 활용, (b)는 이론 분석 병행.
