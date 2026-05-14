# 그래프 라플라시안 (Graph Laplacian) 직관 설명

> 모드: `intuition-first` (concept-tutor 스킬). 그래프 라플라시안을 처음 접하는 독자용.
>
> 작성 맥락: NRPO (`nrpo-research-proposal.md`) 연구 계획의 motivation에 그래프 라플라시안이 핵심 도구로 등장. 본 자료는 그 연결을 §6에서 명시.

---

## 0. 선수지식 체크

이 개념을 이해하려면:

- **벡터·행렬·전치** (`rl-math-prelude-textbook.md` §2)
- **고유값·고유벡터** (`Av = λv` 의미)
- **그래프의 기본**: 노드 (node/vertex), 엣지 (edge), 인접 (adjacency)

세 번째가 흐릿하면 본문 §1에서 빠르게 짚어줍니다.

---

## 1. 직관

### 비유: 친구들의 의견 평준화

20명이 있는 단톡방. 각자 어떤 주제에 점수를 매깁니다 (예: 이번 영화 평점). 시간이 흐르면서 **친한 친구의 점수에 영향을 받아 자기 점수를 조정**합니다.

- 친구가 많은 사람은 영향을 많이 받음 (degree가 높음)
- 친구의 점수와 내 점수의 **차이**가 클수록 더 큰 조정
- 친구가 한 명도 없는 외톨이는 영향 없음 (점수 안 변함)

이 "친구들과의 차이로 인한 변화"를 한 행렬에 다 담은 것이 **그래프 라플라시안 $L$** 입니다. 그리고 그 변화가 시간에 따라 어떻게 진행되는지가:

$$\dot{x} = -L x$$

이 한 줄. 결과는 — 모두 점수가 평균값으로 수렴합니다 (consensus).

### 왜 이게 필요한가

- **Multi-agent / swarm**: 분산된 에이전트들이 통신만으로 합의에 도달하는 알고리즘의 수학적 핵심.
- **데이터 분석**: 비슷한 데이터를 그룹화 (spectral clustering).
- **Graph Neural Network**: 노드 정보를 이웃과 섞는 "메시지 전달"의 표준 도구.
- **NRPO** (사용자 연구): 같은 식 ($r_i - \mu^{\mathcal{N}(i)}$) 이 RL의 baseline 역할로 등장.

이 모든 영역이 같은 행렬을 공유한다는 사실이 처음엔 우연 같지만, 알고 보면 깊은 이유가 있습니다.

---

## 2. 형식화

### 2.1 무방향 그래프

**그래프 (graph)** $G = (V, E)$:
- $V = \{1, 2, \dots, n\}$: 노드 집합
- $E \subseteq V \times V$: 엣지 집합 (무방향이면 $(i,j) = (j,i)$)

예시: 노드 4개, 엣지 4개의 사각형 그래프.

```
    1 ─── 2
    │     │
    4 ─── 3
```

### 2.2 인접 행렬 (Adjacency Matrix) $A$

$n \times n$ 행렬, 정의:

$$A_{ij} = \begin{cases} 1 & (i,j) \in E \\ 0 & \text{otherwise} \end{cases}$$

위 사각형 예:

$$A = \begin{pmatrix} 0 & 1 & 0 & 1 \\ 1 & 0 & 1 & 0 \\ 0 & 1 & 0 & 1 \\ 1 & 0 & 1 & 0 \end{pmatrix}$$

대각은 0 (자기 자신과는 연결 안 함), 무방향이면 대칭.

### 2.3 차수 행렬 (Degree Matrix) $D$

대각행렬, 노드 $i$의 차수 (degree, 연결된 엣지 수):

$$D_{ii} = \sum_j A_{ij} = \deg(i)$$

위 예: 모든 노드의 차수가 2이므로 $D = 2 I$ (단위행렬의 2배).

### 2.4 라플라시안의 정의

**Graph Laplacian / 그래프 라플라시안**:

$$\boxed{L := D - A}$$

위 사각형 예:

$$L = \begin{pmatrix} 2 & -1 & 0 & -1 \\ -1 & 2 & -1 & 0 \\ 0 & -1 & 2 & -1 \\ -1 & 0 & -1 & 2 \end{pmatrix}$$

특징:
- 대각: 차수 (양수)
- 비대각: 연결되어 있으면 $-1$, 아니면 $0$
- 각 행의 합 = 0 (대각이 차수, 비대각의 합이 $-$차수)

### 2.5 핵심 성질 — 4가지

#### 성질 1: 대칭

무방향 그래프면 $L = L^\top$. 따라서 고유값이 모두 실수.

#### 성질 2: 양의 준정부호 (Positive Semi-Definite, PSD)

모든 벡터 $x \in \mathbb{R}^n$에 대해 $x^\top L x \geq 0$.

이게 **가장 중요한 식**입니다. 풀어 쓰면:

$$\boxed{x^\top L x = \frac{1}{2}\sum_{(i,j) \in E} (x_i - x_j)^2}$$

— "엣지로 연결된 노드 쌍 $(i,j)$들의 값 차이의 제곱합". 모두 제곱이라 항상 $\geq 0$.

**이 식이 그래프 라플라시안의 본질**입니다. "이웃 사이 값의 차이를 측정한다."

#### 성질 3: 고유값의 의미

$L$의 고유값을 작은 순서로 $0 = \lambda_1 \leq \lambda_2 \leq \dots \leq \lambda_n$.

- **$\lambda_1 = 0$은 항상**: 대응 고유벡터는 $\mathbf{1} = (1,1,\dots,1)$. 즉 "모두 같은 값"인 벡터는 $L\mathbf{1} = 0$ (모든 차이가 0이므로).
- **$\lambda_1 = 0$의 multiplicity = 연결 성분 수**: 그래프가 한 덩어리면 1개, 두 덩어리로 나뉘면 2개의 0 고유값.
- **$\lambda_2$ — Fiedler value (algebraic connectivity)**: 두 번째로 작은 고유값. 그래프가 얼마나 잘 연결되어 있는지의 척도. $\lambda_2$가 클수록 "튼튼한" 연결.

#### 성질 4: Quadratic form의 최소화

벡터 $x$를 어떻게 정해야 $x^\top L x$를 최소화할까? 답: $x = \mathbf{1}$ (모두 같은 값). 그때 값은 0.

이게 곧 "consensus의 수학적 표현". **모든 노드가 같은 값을 가질 때 라플라시안 quadratic form이 최소화된다.**

### 2.6 Consensus 동역학

다음 미분방정식을 보자:

$$\dot{x}(t) = -L x(t)$$

각 노드의 변화율:

$$\dot{x}_i = -\sum_j L_{ij} x_j = -\deg(i) x_i + \sum_{j \in \mathcal{N}(i)} x_j = \sum_{j \in \mathcal{N}(i)} (x_j - x_i)$$

— "내 값을 이웃들의 값과의 차이만큼 조정한다."

**정리**: 연결된 그래프에서 $t \to \infty$일 때 모든 $x_i$는 초기값의 평균으로 수렴.

증명 스케치: $L$의 고유분해 $L = \sum_k \lambda_k v_k v_k^\top$. 해는 $x(t) = \sum_k e^{-\lambda_k t} (v_k^\top x_0) v_k$. $\lambda_1 = 0$ 항만 살아남고 ($\lambda_2, \lambda_3, \ldots > 0$이라 지수감쇠), 이게 평균값에 해당.

이게 **그래프 라플라시안이 swarm formation의 수학적 핵심**인 이유.

---

## 3. 재직관화

비유와 형식의 연결:

| 형식 | 비유 |
|------|------|
| $L = D - A$ | "내 값에서 이웃들의 값을 빼는 연산자" |
| $x^\top L x = \frac{1}{2}\sum_{(i,j)} (x_i - x_j)^2$ | 친구들 사이의 의견 차이 총량 |
| $L \mathbf{1} = 0$ | 모두 같은 의견이면 변화 없음 |
| $\dot{x} = -Lx$ | 친구들의 의견 차이만큼 내 의견 조정 |
| $\lambda_2$ Fiedler value | 의견 평준화가 얼마나 빨리 일어나는가의 속도 상수 |
| $\lambda_2$ 큼 | 그래프 잘 연결됨 → 빠르게 합의 도달 |
| $\lambda_2 = 0$ | 그래프 분리 → 두 그룹은 절대 합의 안 됨 |

### 연속 라플라시안과의 연결 (보너스)

$\mathbb{R}^n$ 위 함수의 라플라시안 연산자:

$$\Delta f = \sum_i \frac{\partial^2 f}{\partial x_i^2}$$

이건 "한 점의 값 vs 주변 값의 평균"을 잰다 (열 방정식 $\partial f / \partial t = \Delta f$의 의미). **그래프 라플라시안 $L$은 이의 이산 버전**입니다. 그래서 같은 이름.

---

## 4. 응용

### 4.1 Multi-Agent Consensus / Swarm Control

분산된 드론, 로봇이 통신만으로 합의에 도달:

$$\dot{x}_i = \sum_{j \in \mathcal{N}(i)} (x_j - x_i)$$

이게 leader-follower formation, flocking, 분산 평균 추정 알고리즘의 토대.

대표 논문: Olfati-Saber, Fax, Murray (2007) "Consensus and Cooperation in Networked Multi-Agent Systems".

### 4.2 Spectral Clustering

데이터 포인트 간 유사도 그래프를 만들고, $L$의 작은 고유벡터들로 데이터를 클러스터링.

핵심 idea: $\lambda_2, \lambda_3, \ldots$의 고유벡터들이 그래프를 자연스럽게 자르는 방향을 알려준다 (Fiedler vector가 그래프를 두 덩어리로 가르는 최적 cut).

### 4.3 Graph Neural Network (GNN)

GNN의 message passing은 본질적으로:

$$h^{(l+1)} = \sigma(W h^{(l)} + L h^{(l)} \cdot \theta)$$

같은 형태로 라플라시안을 통한 이웃 정보 통합. Spectral GNN (ChebNet, GCN)은 직접 $L$의 고유분해를 사용.

### 4.4 Image Segmentation

이미지 픽셀을 노드, 인접 픽셀을 엣지로 보면 그래프. $L$의 고유벡터로 영상 분할 (graph cut).

### 4.5 Random Walk on Graphs

라플라시안 $L_{rw} = D^{-1} L$가 **random walk**의 generator. PageRank, 추천 시스템, diffusion process 모두 여기 기반.

### 4.6 Manifold Learning

Laplacian Eigenmaps, Diffusion Maps — 고차원 데이터를 저차원으로 임베딩할 때 라플라시안의 고유분해 사용.

---

## 5. 함정 / 오해

### 함정 1: 부호 규약

일부 책/논문은 $L = A - D$ (부호 반대)를 쓴다. 그러면 PSD가 아니라 negative semi-definite. **사용 시 부호 규약 항상 명시.**

### 함정 2: 변형들

- **Symmetric normalized**: $L_{sym} = D^{-1/2} L D^{-1/2} = I - D^{-1/2} A D^{-1/2}$
- **Random walk normalized**: $L_{rw} = D^{-1} L = I - D^{-1} A$
- **Combinatorial Laplacian**: 본 문서의 $L = D - A$ (가장 기본)

GCN 같은 GNN은 보통 $L_{sym}$을 쓴다. 어느 변형인지 항상 확인.

### 함정 3: 방향 그래프

방향 그래프 (directed graph)면 $A$가 비대칭, 따라서 $L$도 비대칭, 고유값이 복소수일 수 있다. 본 문서의 결과들은 모두 무방향 그래프 가정.

### 함정 4: 가중 그래프

엣지에 가중치 (weight) 있으면 $A_{ij}$가 0/1이 아닌 양수. $D$도 가중 차수. 이론은 같지만 수치만 다름.

### 함정 5: Quadratic form의 부호

$x^\top L x \geq 0$은 PSD 조건이고 항상 성립. 단, $x^\top L x = 0$이려면 $x$가 $\mathbf{1}$ (또는 연결 성분별 상수)이어야 함.

### 헷갈리는 인접 개념

- **Adjacency matrix $A$ vs Laplacian $L$**: $A$는 "누가 연결되어 있나", $L$은 "그 연결로 어떤 dynamics가 생기나".
- **Incidence matrix $B$**: $L = B B^\top$의 관계 (각 엣지를 행으로 갖는 행렬). 라플라시안의 또 다른 표현.

---

## 6. 사용자 NRPO 연구와의 연결

`nrpo-research-proposal.md` §1의 핵심 식:

$$A^i_{j,t} = \frac{r^i_{j,t} - \mu^{\mathcal{N}(i)}_{j,t}}{\sigma^{\mathcal{N}(i)}_{j,t} + \epsilon}$$

분자 $r^i_{j,t} - \mu^{\mathcal{N}(i)}_{j,t}$는 결국 "내 보상 − 이웃 평균 보상". 이걸 모든 에이전트에 대해 한 줄에 모으면:

$$r - \mu^{\mathcal{N}} = (I - D^{-1} A)\, r = L_{rw}\, r$$

즉 **NRPO의 baseline subtraction은 random-walk normalized Laplacian을 보상 벡터에 적용한 것**과 정확히 일치합니다. 이게 우연이 아니라 깊은 구조적 일치 — swarm consensus의 수학과 GRPO baseline의 수학이 같은 도구를 공유하는 이유.

이 사실이 NRPO 논문의 §3 "Background" + §4.2 "Connection to Graph Laplacian"의 핵심 propositions 토대가 됩니다.

논문 작성 시 이 절은:

> "**Proposition 1**. Let $r \in \mathbb{R}^N$ be the per-step reward vector and let $\mathcal{N}$ define a graph $G = (V, E)$ over the agents. The NRPO advantage numerator $r - \mu^{\mathcal{N}}$ equals $L_{rw} r$, where $L_{rw} = D^{-1}L$ is the random-walk normalized graph Laplacian."

같은 형태로 명시할 수 있습니다 (한 줄짜리 proposition + 한 줄짜리 증명).

---

## 7. 다음에 읽을 것

- **개론서**: Spielman, *Spectral and Algebraic Graph Theory* (free PDF) — Yale 강의 노트, 매우 자세함.
- **응용 입문**: Mesbahi & Egerstedt (2010) *Graph Theoretic Methods in Multiagent Networks*.
- **Spectral 관점**: Chung (1997) *Spectral Graph Theory* — 고전.
- **GNN 시각**: Bruna et al. (2014) "Spectral Networks and Locally Connected Networks on Graphs" — Spectral GNN 원조.
- **Consensus**: Olfati-Saber, Fax, Murray (2007) survey — swarm/multi-agent에서 가장 중요한 한 편.

---

## 요약 — 한 단락

그래프 라플라시안 $L = D - A$는 그래프 위에서 "이웃 사이의 값 차이"를 한 행렬에 담은 도구다. 그 quadratic form $x^\top L x = \frac{1}{2}\sum_{(i,j) \in E}(x_i - x_j)^2$는 차이의 총량을 재고, 미분방정식 $\dot{x} = -Lx$는 모든 노드를 평균값으로 수렴시킨다. 이게 multi-agent consensus, spectral clustering, GNN, 그리고 사용자의 NRPO 연구가 모두 같은 행렬을 공유하는 이유다. NRPO의 neighbor-relative baseline은 이 라플라시안의 random-walk 정규화 형태를 RL 보상 벡터에 적용한 것과 정확히 같으며, 이 사실이 알고리즘적 motivation의 핵심이 된다.
