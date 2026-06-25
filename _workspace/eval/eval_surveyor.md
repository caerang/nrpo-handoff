# 참신성·갭 실재성 평가 (Surveyor)

> 평가자: literature-surveyor (선행 연구 조사관)
> 평가 대상: NRPO — GRPO를 군집 비행 제어(swarm formation control)에 적용
> 평가일: 2026-06-11
> 방법: 대상 자료 7편 정독 + WebSearch 멀티앵글 8회(방법/문제/응용/이론 각도) + 핵심 경쟁 논문 본문/HTML fetch 6편
> 본문 접근 상태: M²GRPO(2604.19404) HTML 전문 확인 ✓ / GRPO-GCC(2510.08607) PDF 일부 추출(핵심 수식 미확보, abstract+토픽요약 기반) / STAS(2304.07520) HTML 확인 ✓ / Dependence-Graph PG(2601.21523) HTML 확인 ✓ / Neighbor-GRPO(2511.16955) abstract 기반

---

## 종합 판정 (참신성이 충분한가 + 위험도)

**판정: 조건부 참신성 인정 — "도메인+공식화 조합"은 새롭지만, '공간 이웃 group-relative advantage'라는 핵심 메커니즘 자체는 더 이상 무주공산이 아니다. 위험도 中(Medium-High).**

- **갭 실재성: 대체로 참(검색 부족 아님).** M²GRPO의 세 가지 약점(episode-level advantage / 이웃 정보 미반영 / KL 부재)은 M²GRPO 본문 전문 확인으로 **모두 사실로 검증됨**. "swarm formation에 GRPO를 직접 적용한 검증 논문은 M²GRPO 외 사실상 없음"도 현재까지 유효(2026-06 기준 정식 매칭 없음).
- **그러나 핵심 차별점(공간 이웃 기반 step-level relative advantage)은 '아무도 안 했다'가 아니다.** 2025-10에 **GRPO-GCC(arXiv:2510.08607)**가 "공간 격자상 이웃 group과의 상대 비교로 advantage 계산"을 이미 제안했다. 도메인(공공재 게임 vs. formation control)과 시간 축(episode vs. step)이 다르지만, **"GRPO group을 공간 이웃으로 재정의한다"는 NRPO의 1번 contribution의 골격은 선점되어 있다.** 이를 Related Work에서 다루지 않으면 reviewer가 novelty를 깎을 결정적 약점이 된다.
- **반대로, 진짜 방어 가능한 참신성**은 (i) **Graph Laplacian(random-walk) 동치 명제 + consensus 동역학과의 연결**, (ii) **Signal Degradation이라는 실패 모드의 식별·수학적 특성화**, (iii) **analytical Gaussian KL이 log-std를 anchoring하는 메커니즘**의 세 묶음이다. 이 세 가지는 검색에서 정확한 선행이 발견되지 않았고, NRPO의 실제 buy-in 포인트로 보인다.
- **결론**: "group 재정의"만을 1번 contribution으로 전면에 내세우면 GRPO-GCC에 부분 선점당해 위험하다. **무게중심을 (Laplacian 동치 + Signal Degradation + analytical KL)로 옮기고, group 재정의는 "formation 도메인으로의 이식 + step-level화"로 포지셔닝**해야 안전하다.

---

## 1. 갭 실재성 검증 (근거·출처)

### 갭 A — "M²GRPO의 advantage는 episode-level이라 step 신호가 없다" → **참(검증됨)**

M²GRPO HTML 전문(arxiv.org/html/2604.19404) 확인 결과, 식 (5) `A^i_j = (R^i_j − R̄^i)/(Std^i(R)+τ)`는 **episodic return R을 사용하며 시간 첨자 t가 없음**. fetch 응답 직접 인용: "The advantage is **episode-level**. Since the formula uses episodic returns without time-step subscripts, the same advantage value applies across all timesteps within that episode." → 프로젝트 deep-dive(§3.6)와 일치. **갭 실재.**

### 갭 B — "M²GRPO는 이웃(cross-agent) 정보를 advantage에 반영하지 않는다" → **참(검증됨, 단 미묘한 주의점 있음)**

- M²GRPO 식 (5)의 정규화는 **고정 에이전트 i에 대해 G개 병렬 환경에 걸쳐(column 방향)** 평균/표준편차를 계산. fetch 직접 인용: "normalization is computed over the G parallel environments for a fixed agent i, **not across agents**." → 즉 **다른 에이전트의 보상은 advantage 계산에 들어가지 않음**. 갭 실재.
- ⚠️ **주의(반드시 초안 반영)**: M²GRPO arXiv **abstract**는 "group-relative advantages are obtained by **normalizing rewards across agents within each episode**"라고 기술하여, 마치 cross-agent 정규화를 하는 것처럼 읽힌다. 본문 식 (5)는 명백히 per-agent across-environment인데 abstract 문구가 느슨하다. NRPO 초안이 "M²GRPO는 cross-agent를 안 한다"를 주장할 때, reviewer가 abstract만 읽고 "M²GRPO도 across agents라고 써 있는데?"라고 반박할 수 있다. → **초안에서 식 (5)를 직접 인용하며 "abstract의 표현과 달리 실제 정규화 축은 환경(G)이다"를 명시**해 선제 방어할 것.

### 갭 C — "M²GRPO에 KL regularization이 없다" → **참(검증됨)**

M²GRPO HTML 확인: "**No KL divergence term** appears in the loss function. The optimization uses only the PPO-clip objective (eq. 6)." → GRPO 원논문(DeepSeekMath 2402.03300)은 β·D_KL(π_θ‖π_ref) 항을 두지만 M²GRPO는 생략. **갭 실재.** 다만 "KL을 더하는 것" 자체는 GRPO 원형으로의 복귀에 불과하므로, NRPO의 KL 기여는 **"analytical Gaussian KL이 log-std anchoring을 한다"는 메커니즘적 차별점**으로만 참신성을 확보할 수 있음(§2 참조).

### 갭 D — "swarm formation control에 GRPO 직접 적용 검증 논문이 사실상 없다" → **대체로 참(현재까지)**

- "GRPO formation control", "GRPO flocking/consensus", "NRPO swarm formation" 키워드 직접 매칭 없음(검색 4회). formation/flocking RL은 PPO/MAPPO/DDPG/GNN 기반이 주류이며 GRPO 계열은 안 보임.
- M²GRPO는 pursuit-evasion(추격)이지 formation이 아님 → "formation × GRPO"는 여전히 빈 칸.
- **단, 이것은 "응용 갭"이지 "알고리즘 갭"이 아니다.** 응용 갭만으로는 prospect 문서(Angle 4) 스스로 인정하듯 incremental reject 위험. 알고리즘 novelty(Laplacian/SD/KL)가 갭을 메워야 함.

### 종합

세 가지 M²GRPO 약점 갭(A·B·C)은 **검색 부족이 아니라 실제 미해결**임을 본문 전문으로 확정. 응용 갭(D)도 유효. **그러나 "공간 이웃 group-relative advantage" 자체의 미개척성(아래 §2)은 검증 결과 부분적으로 깨졌다.**

---

## 2. 참신성 위협 요소 (유사 선행 목록)

위협도 순으로 정리. ★ = NRPO 핵심 contribution과의 충돌 강도.

### ★★★ (강) GRPO-GCC — Spatial Public Goods Games (arXiv:2510.08607, 2025-10)
- **저자**: Zhaoqilin Yang, Chanchan Li, Tianqi Liu, Hongxin Zhao, Youliang Tian
- **핵심**: 공간 격자(lattice)상에서 각 에이전트가 **자기 즉시 이웃(spatial neighborhood) group과 비교하여 group-relative advantage를 계산**. "agents measure their performance relative to their spatial neighborhood group ... encourages agents to outperform their immediate spatial neighbors" (토픽 요약 직접 인용).
- **NRPO와의 충돌**: NRPO contribution 1("group을 공간 이웃으로 재정의")의 **개념적 핵심을 8개월 먼저 제안**. 즉 "GRPO group = 공간 이웃"은 NRPO 최초가 아님.
- **NRPO가 여전히 다른 점**(방어선): (1) 도메인 — GRPO-GCC는 게임이론 lattice 협력 진화이지 로봇 formation control이 아님(fetch 확인: "purely game theory simulation ... not robotics or swarm control"). (2) 시간 축 — GRPO-GCC advantage는 **episode-level**(토픽 요약상)인 반면 NRPO는 **step-level**. (3) Graph Laplacian 동치/consensus 연결 없음(추출된 범위 내 미언급). (4) GCC라는 별도 global constraint가 핵심이고 이웃 비교는 그 일부.
- **상태**: PDF 일부 추출. 핵심 advantage **수식 원문 미확보**(PDF 인코딩으로 §3 추출 실패) → step/episode 여부와 std 정규화 형태는 **abstract+토픽요약 기반**으로 표기. **초안 작성 전 본문 직접 정독 필수**(이 한 편이 novelty 방어의 성패를 가름).

### ★★★ (강) STAS — Spatial-Temporal Return Decomposition (arXiv:2304.07520, 2023)
- **핵심**: cooperative MARL의 credit assignment를 **시간(temporal) + 공간(agent) 양 차원**에서 분해. Shapley value로 글로벌 episodic return을 각 (timestep, agent)에 재분배.
- **NRPO와의 충돌**: "spatial credit assignment in MARL"이라는 표현·문제의식이 직접 겹침. NRPO가 "step-level + cross-agent credit"을 novelty로 내세울 때 STAS가 "이미 spatial-temporal credit을 한다"로 반격당할 수 있음.
- **NRPO가 다른 점**(방어선): STAS의 "spatial"은 **물리적 이웃이 아니라 글로벌 보상의 '에이전트 차원'**(fetch 직접 인용: "The 'spatial' dimension refers to the agent dimension ... not physical proximity"). 또한 STAS는 **value-decomposition + Shapley(critic 기반)**이며 critic-free GRPO가 아님. NRPO는 (i) 물리적 공간 이웃 그래프, (ii) critic-free, (iii) Laplacian 동치라는 점에서 구분됨. **단 Related Work에서 STAS를 인용하고 "우리의 spatial은 물리 이웃 그래프, critic-free"라고 명시적으로 선긋기 필요.**

### ★★ (중) Explicit Credit Assignment via Local Rewards & Dependence Graphs (arXiv:2601.21523, 2026-01)
- **핵심**: local reward + **dependence graph 기반 causal reachability**로 credit assignment. critic 기반(GAE-λ), reverse world model로 그래프 추정. 환경 LBF/SMAClite.
- **NRPO와의 충돌**: "그래프 구조로 multi-agent credit을 푼다"는 점에서 인접. 다만 그래프의 의미가 **인과 도달(causal reachability)**이지 공간 이웃 평균이 아니며, critic 기반이고 Laplacian/consensus와 무관. **위협 약함, 그러나 "graph-based credit assignment" 클러스터의 최신작이므로 Related Work에 1줄 인용 권장.**

### ★★ (중) GiGPO — Group-in-Group Policy Optimization (NeurIPS 2025, arXiv:2505.10978)
- **핵심**: episode-level + step-level **2층 group 구조**로 multi-step credit assignment. (LLM 에이전트 도메인)
- **NRPO와의 충돌**: NRPO가 강조하는 "step-level group-relative advantage"를 GiGPO가 이미 group-in-group으로 구현(peer-reviewed). NRPO의 "step-level화"는 GiGPO와 차별화 서술이 필요. **NRPO 다른 점**: GiGPO의 step-group은 "동일 anchor state를 거친 trajectory들"이지 **공간 이웃**이 아님. NRPO는 cross-agent 공간 이웃. 도메인도 LLM vs robot. → 구분 가능하나 "step-level이 새롭다"는 톤은 피해야 함(이미 GiGPO 존재).

### ★ (약) Neighbor GRPO (arXiv:2511.16955, 2025-11)
- **핵심**: 이름이 "Neighbor GRPO"로 NRPO와 충돌 우려되나, 실제는 **flow-based 이미지 생성 모델 정렬**용. "neighbor"는 base noise 주변 초기노이즈 perturbation을 의미. multi-agent/swarm과 무관.
- **충돌**: 개념 충돌 없음. **단 명칭 충돌(naming collision)** — "Neighbor ~ Policy Optimization"이 이미 존재하므로, NRPO의 "Neighbor-Relative"가 검색·인용에서 혼동될 수 있음. 명칭 유지는 가능하나 abstract 첫 문장에서 "spatial neighbor agents in a swarm"임을 분명히 할 것.

### ☆ (배경) M-GRPO / MAGRPO / MHGPO / GRPO continuous control 등
- 모두 LLM 협업 또는 단일 에이전트 robotics. swarm formation의 공간 이웃 advantage와 직접 충돌하지 않음. 배경 인용용.

---

## 3. 경쟁 구도 (NRPO vs 최근접 선행)

| 축 | M²GRPO (2604.19404) | **GRPO-GCC (2510.08607)** | STAS (2304.07520) | **NRPO (제안)** |
|----|----|----|----|----|
| group 정의 | 같은 agent의 G개 환경 | **공간 격자 이웃** | (해당 없음, Shapley 분해) | **공간 이웃 그래프 𝒩(i)** |
| advantage 축 | column(환경) | 이웃 group | (timestep×agent 재분배) | row(이웃) |
| 시간 입도 | **episode-level** | episode-level(추정) | step별 재분배 | **step-level** |
| critic | 없음(critic-free) | 없음(critic-free) | 있음(value+Shapley) | 없음(critic-free) |
| Laplacian/consensus 연결 | ✗ | ✗(추출 범위 내) | ✗ | **✓ random-walk L_rw 동치 명제** |
| KL 정규화 | ✗ | global cooperation constraint(별물) | ✗ | **✓ analytical Gaussian KL** |
| 실패모드 분석 | ✗ | ✗ | ✗ | **✓ Signal Degradation** |
| 도메인 | 수중 추격(robot) | 공공재 게임(lattice) | MPE 협력 | **V-formation 비행제어(robot)** |
| 검증 | sim+실로봇, seed 분산 빈약 | 시뮬 | 시뮬 | sim, 3 seeds(N=5 3/3 PASS) |

**최근접 경쟁 = GRPO-GCC.** "GRPO group을 공간 이웃으로" 아이디어를 선점. **NRPO의 우위**:
- formation control이라는 **연속제어 robot 도메인**(GRPO-GCC는 이산 게임).
- **step-level** 신호(GRPO-GCC는 episode-level로 추정).
- **Graph Laplacian random-walk 동치 명제**로 consensus 제어이론과의 수학적 다리(GRPO-GCC에 없음) — **이것이 NRPO 고유성의 진짜 핵.**
- **Signal Degradation 식별 + analytical KL 처방** — 두 논문 모두에 없는 NRPO 단독 기여.

**NRPO의 열위/리스크**:
- "group을 공간 이웃으로 재정의"라는 contribution 1의 표현이 GRPO-GCC와 정면 충돌. **표현을 바꾸지 않으면 novelty 점수 손실.**
- step-level 자체는 GiGPO(NeurIPS'25)가 이미 함 → "step-level이 새롭다" 톤 금지.
- 실험 규모(N=3,5, seed 3개)가 경쟁 논문 대비 작음. 이건 surveyor 범위 밖이나 novelty를 "실험으로 보강"하기엔 빈약.

---

## 4. Related Work 누락·보강 권고

현재 `paper-draft.md` §7 Related Work는 MAPPO/MADDPG/COMA/QMIX, DeepSeekMath/M²GRPO, difference rewards, Olfati-Saber/Reynolds/Vásárhelyi, PPO/RLHF KL를 인용. **GRPO의 multi-agent/spatial 확장 클러스터가 통째로 누락**되어 있어, 현 상태로는 reviewer가 "선행을 모른다"고 판단할 위험이 크다.

### 반드시 추가(누락 시 reject 사유)
1. **GRPO-GCC (2510.08607)** — 공간 이웃 group-relative advantage의 직접 선행. "우리는 이를 (i) 연속제어 formation 도메인으로, (ii) step-level로, (iii) Laplacian 동치와 함께 확장한다"로 **명시적 차별화 문단** 작성. ★최우선.
2. **STAS (2304.07520)** — spatial credit assignment. "STAS의 spatial=에이전트 차원/Shapley/critic 기반인 반면, NRPO는 물리 이웃 그래프/critic-free"로 선긋기.
3. **GiGPO (2505.10978, NeurIPS'25)** — step-level group 구조. "GiGPO의 step-group은 anchor-state trajectory, NRPO는 cross-agent 공간 이웃"으로 구분.

### 추가 권장(있으면 깊이 ↑)
4. **MAGRPO (2508.04652)** — CTDE × group-relative 정식화. GRPO의 multi-agent 계보 정리에 필요.
5. **Dependence-Graph PG (2601.21523)** — graph-based MARL credit assignment 최신작. 1줄 인용.
6. **Khanda et al. GRPO continuous control (2507.19555)** — robotics용 GRPO 이론 기반. "단일 에이전트 GRPO의 연속제어 확장"으로 배경 인용.
7. **GNN formation/flocking RL** — PGAT-MAPFL, Graph Attention Network formation(arXiv:2409.01953), Graph-based MARL UAV swarm(ScienceDirect S1270963824002992). "기존 graph-MARL formation은 GNN으로 관측을 인코딩할 뿐 advantage를 그래프로 정의하지 않는다 — NRPO는 advantage 자체를 Laplacian으로 정의"라는 차별화 가능. **이 선긋기가 NRPO 고유성을 가장 선명하게 부각.**

### 표현 수정 권고
- Contribution 1의 "redefines the comparison group ... to spatial neighbors"는 GRPO-GCC와 충돌 → **"first to bring spatial-neighbor group-relative advantage to *continuous-control swarm formation*, with a *step-level* formulation and a *graph-Laplacian equivalence*"**로 한정·강화.
- §2.2에서 M²GRPO 식 (5)를 직접 인용하고 "abstract의 'across agents' 표현과 달리 정규화 축은 병렬환경 G"임을 각주로 방어(§1 갭 B 주의점).

---

## 조사한 핵심 선행 연구 목록 (제목·연도·출처·관계)

| # | 제목 (저자, 연도) | 출처 | NRPO와의 관계 | 확인 수준 |
|---|----|----|----|----|
| 1 | M²GRPO: Mamba-based Multi-Agent GRPO for Biomimetic Underwater Robots Pursuit (Feng et al., 2026) | arXiv:2604.19404 | **직접 baseline.** group=G환경, episode-level, KL 없음, 이웃정보 advantage 미반영 — 세 갭 모두 본문 확인 | HTML 전문 ✓ |
| 2 | GRPO-GCC: Spatial Public Goods Games via GRPO w/ Global Cooperation Constraint (Yang et al., 2025) | arXiv:2510.08607 | **최근접 위협★★★.** 공간 이웃 group-relative advantage 선점(게임이론, episode-level 추정) | PDF 일부+토픽요약(수식 미확보) |
| 3 | STAS: Spatial-Temporal Return Decomposition for MARL (2023) | arXiv:2304.07520 | 위협★★★. spatial credit assignment지만 spatial=에이전트차원/Shapley/critic기반 | HTML ✓ |
| 4 | GiGPO: Group-in-Group Policy Optimization (Feng et al., 2025) | arXiv:2505.10978, NeurIPS 2025 | 위협★★. step-level group(2층)을 선점, 단 LLM·anchor-state 기반 | abstract/survey 기반 |
| 5 | Explicit Credit Assignment via Local Rewards & Dependence Graphs (2026) | arXiv:2601.21523 | 위협★★. graph기반 credit(인과도달, critic기반) | HTML ✓ |
| 6 | Neighbor GRPO: Contrastive ODE Policy Optimization Aligns Flow Models (He et al., 2025) | arXiv:2511.16955 | 명칭충돌만(이미지생성, swarm 무관) | abstract 기반 |
| 7 | MAGRPO: LLM Collaboration with MARL (Liu et al., 2025) | arXiv:2508.04652 | 배경. CTDE×group-relative 정식화 | survey 기반 |
| 8 | GRPO for Continuous Control: Theoretical Framework (Khanda et al., 2025) | arXiv:2507.19555 | 배경. 단일에이전트 GRPO 연속제어 이론 | survey 기반 |
| 9 | DeepSeekMath / GRPO 원논문 (Shao et al., 2024) | arXiv:2402.03300 | 조상. group-relative advantage + KL-to-ref 원형 | deep-dive 정독 ✓ |
| 10 | Graph Attention formation control of drones (2024) | arXiv:2409.01953 | 대조군. graph로 관측 인코딩(advantage 정의 아님) | search 기반 |
| 11 | Graph-based MARL for large-scale UAV swarm control | ScienceDirect S1270963824002992 | 대조군. GNN formation, advantage 비-그래프 | search 기반 |
| 12 | Olfati-Saber consensus/flocking (2006) / Reynolds (1987) | IEEE TAC / SIGGRAPH | NRPO Laplacian 동치의 제어이론 토대 | draft 인용 확인 ✓ |

---

## 핵심 결론 5~8줄 요약

1. **M²GRPO의 세 약점(episode-level / 이웃 advantage 미반영 / KL 부재)은 본문 전문 확인 결과 모두 실재** — NRPO의 갭 주장은 검색 부족이 아니라 사실이다.
2. **그러나 "GRPO group을 공간 이웃으로 재정의"라는 NRPO contribution 1의 핵심은 GRPO-GCC(arXiv:2510.08607, 2025-10)가 게임이론 도메인에서 8개월 먼저 제안** — "아무도 안 했다"는 깨졌다. 위험도 中(Medium-High).
3. **NRPO의 진짜 방어 가능한 novelty는 세 가지**: (i) Graph Laplacian random-walk 동치 명제 + consensus 제어이론 연결, (ii) Signal Degradation 실패모드 식별·특성화, (iii) analytical Gaussian KL의 log-std anchoring — 이 묶음은 검색에서 정확한 선행이 없다.
4. **무게중심 이동 권고**: contribution 1을 "group 재정의" 단독으로 내세우지 말고 "연속제어 formation 도메인 + step-level + Laplacian 동치"로 한정·강화하라(GRPO-GCC·GiGPO·STAS와 정면충돌 회피).
5. **Related Work 치명적 누락**: 현재 초안에 GRPO-GCC·STAS·GiGPO가 전부 빠져 있다 — 추가하고 명시적 선긋기 문단을 쓰지 않으면 reviewer가 "선행 미숙지"로 reject할 수 있다(최우선 보강).
6. **방어 디테일**: M²GRPO abstract는 "normalizing across agents"라 오기되어 있으나 본문 식 (5)는 병렬환경(G) 정규화다 — 초안에서 식 (5)를 직접 인용해 선제 방어할 것.
7. **미완 확인 1건**: GRPO-GCC 본문 advantage 수식(step/episode 여부, std 형태)을 추출하지 못했다 — novelty 방어의 성패를 가르므로 **집필 전 본문 정독 필수**(현재는 abstract+토픽요약 기반).
