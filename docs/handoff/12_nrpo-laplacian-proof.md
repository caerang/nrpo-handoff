# NRPO Baseline = Graph Laplacian 동치 증명

> **명제**: NRPO의 어드밴티지 분자 $(r^i - \mu^{\mathcal{N}(i)})$는  
> 정규화 그래프 라플라시안 $L_{rw}$를 보상 벡터 $\mathbf{r}$에 적용한 값의 $i$번째 원소와 동치다.
>
> $$r^i - \mu^{\mathcal{N}(i)} = (L_{rw}\,\mathbf{r})_i$$

---

## 1. 그래프 정의와 기호

에이전트 집합 $V = \{1, 2, \ldots, N\}$, 이웃 관계를 나타내는 엣지 집합 $E$로 구성된 그래프 $G = (V, E)$를 정의한다.

**가정 (Assumption)**: 엣지는 **비가중치(unweighted)**, **무향(undirected)**이다.

| 기호 | 정의 |
|------|------|
| $\mathcal{N}(i)$ | 에이전트 $i$의 이웃 집합 $= \{k : (i,k) \in E\}$ |
| $d_i$ | 에이전트 $i$의 차수 (degree) $= \|\mathcal{N}(i)\|$ |
| $A \in \mathbb{R}^{N \times N}$ | 인접 행렬 (Adjacency matrix): $A_{ik} = 1$ if $k \in \mathcal{N}(i)$, else $0$ |
| $D \in \mathbb{R}^{N \times N}$ | 차수 행렬 (Degree matrix): $D = \mathrm{diag}(d_1, d_2, \ldots, d_N)$ |
| $\mathbf{r} \in \mathbb{R}^N$ | 보상 벡터: $r_i$는 step $t$에서 에이전트 $i$의 즉시 보상 (step·환경 인덱스 $j,t$ 생략) |

---

## 2. 라플라시안 행렬 정의

### 비정규화 라플라시안 (Unnormalized Laplacian)

$$L = D - A$$

원소 표현:

$$L_{ik} = \begin{cases} d_i & \text{if } i = k \\ -1 & \text{if } k \in \mathcal{N}(i) \\ 0 & \text{otherwise} \end{cases}$$

### 정규화 라플라시안 — Random Walk 버전 (RW Laplacian)

$$L_{rw} = D^{-1}L = I - D^{-1}A$$

원소 표현:

$$(L_{rw})_{ik} = \begin{cases} 1 & \text{if } i = k \\ -\dfrac{1}{d_i} & \text{if } k \in \mathcal{N}(i) \\ 0 & \text{otherwise} \end{cases}$$

---

## 3. 증명

**목표**: $(L_{rw}\,\mathbf{r})_i = r^i - \mu^{\mathcal{N}(i)}$ 임을 보인다.

**Step 1** — $L_{rw}\,\mathbf{r}$의 $i$번째 원소를 행렬-벡터 곱으로 전개한다.

$$
(L_{rw}\,\mathbf{r})_i = \sum_{k=1}^{N} (L_{rw})_{ik}\, r_k
$$

**Step 2** — $(L_{rw})_{ik}$의 정의(§2)를 대입하여 세 구간으로 분리한다.

$$
= (L_{rw})_{ii}\, r_i
  + \sum_{k \in \mathcal{N}(i)} (L_{rw})_{ik}\, r_k
  + \sum_{k \notin \mathcal{N}(i),\, k \neq i} (L_{rw})_{ik}\, r_k
$$

$$
= 1 \cdot r_i
  + \sum_{k \in \mathcal{N}(i)} \left(-\frac{1}{d_i}\right) r_k
  + 0
$$

**Step 3** — 정리한다.

$$
= r_i - \frac{1}{d_i} \sum_{k \in \mathcal{N}(i)} r_k
$$

**Step 4** — $d_i = |\mathcal{N}(i)|$이므로:

$$
= r_i - \frac{1}{|\mathcal{N}(i)|} \sum_{k \in \mathcal{N}(i)} r_k
$$

**Step 5** — 이웃 평균의 정의 $\mu^{\mathcal{N}(i)} = \dfrac{1}{|\mathcal{N}(i)|}\displaystyle\sum_{k \in \mathcal{N}(i)} r_k$를 대입한다.

$$
\boxed{(L_{rw}\,\mathbf{r})_i = r^i - \mu^{\mathcal{N}(i)}}
$$

$\square$

---

## 4. 비정규화 라플라시안과의 관계

비정규화 라플라시안으로도 표현할 수 있다.

$$
(L\,\mathbf{r})_i = d_i\, r_i - \sum_{k \in \mathcal{N}(i)} r_k = d_i \left(r^i - \mu^{\mathcal{N}(i)}\right)
$$

따라서:

$$
r^i - \mu^{\mathcal{N}(i)} = \frac{1}{d_i}(L\,\mathbf{r})_i = (D^{-1}L\,\mathbf{r})_i = (L_{rw}\,\mathbf{r})_i
$$

즉 **두 라플라시안 모두 같은 구조를 공유**하며, $L_{rw}$는 차수로 정규화한 버전이다.

| 라플라시안 | $(\ \cdot\ \mathbf{r})_i$ | NRPO와의 관계 |
|-----------|--------------------------|--------------|
| $L = D - A$ | $d_i(r^i - \mu^{\mathcal{N}(i)})$ | 차수 $d_i$배 스케일 |
| $L_{rw} = D^{-1}L$ | $r^i - \mu^{\mathcal{N}(i)}$ | **정확히 동치** |

---

## 5. Consensus 동역학과의 연결

연속시간 Consensus 동역학은 다음과 같이 정의된다:

$$\dot{\mathbf{x}} = -L\,\mathbf{x}$$

에이전트 $i$에 대한 스칼라 전개:

$$
\dot{x}_i = -(L\,\mathbf{x})_i = -\left(d_i x_i - \sum_{k \in \mathcal{N}(i)} x_k\right) = -d_i\left(x_i - \mu^{\mathcal{N}(i)}_x\right)
$$

$L_{rw}$ 기반으로 정규화하면:

$$\dot{\mathbf{x}} = -L_{rw}\,\mathbf{x} \implies \dot{x}_i = -(x_i - \mu^{\mathcal{N}(i)}_x)$$

**NRPO의 어드밴티지 $(r^i - \mu^{\mathcal{N}(i)})$는 이 dynamics에서 $x = r$로 놓았을 때의 "이웃 평균 대비 편차"**, 즉 consensus가 줄이려는 양과 정확히 같은 구조다.

RL의 해석: NRPO 학습 신호는 에이전트 $i$에게 "이웃 평균 보상보다 더 받은 만큼 강화"하라고 지시한다. 이것은 formation control에서 모든 에이전트가 동일한 상태(consensus)를 향해 수렴하는 동역학을 RL 신호로 옮긴 것이다.

---

## 6. 증명의 전제 조건과 한계

### 전제
- **비가중치 그래프**: $A_{ik} \in \{0, 1\}$. 가중치 그래프로 확장하면 $\mu^{\mathcal{N}(i)}$가 가중 평균이 되고 $L_{rw}$는 일반화된 $D^{-1}W$ 형태가 된다 (동치 구조는 유지).
- **무향 그래프**: $A_{ik} = A_{ki}$. k-NN으로 이웃을 정의하면 방향이 생길 수 있어 $A$가 비대칭이 될 수 있다. 이 경우 $L_{rw}$는 비대칭이지만 정의는 그대로 성립한다.

### 한계: 행동 독립성 가정
이 동치 증명은 순수하게 **대수적(algebraic)**이다. RL에서 이웃 평균이 유효한 baseline이 되려면 추가 조건이 필요하다:

> $\mu^{\mathcal{N}(i)}_{j,t}$가 에이전트 $i$의 행동 $a^i_t$에 **독립적**이어야 gradient가 편향되지 않는다.

실제 환경에서는 $i$의 행동이 이웃의 다음 상태·보상에 영향을 줄 수 있다. 그러나 step-level에서 즉시 보상 $r^k_{j,t}$는 이전 step $t-1$의 행동 결과이므로, $a^i_t$와 독립이라는 근사가 성립한다. 즉 **동일 step의 즉시 보상끼리 비교**하는 NRPO의 구조가 이 독립성 조건을 자연스럽게 만족시킨다.

---

## 7. 전체 흐름 요약

$$
\underbrace{r^i - \mu^{\mathcal{N}(i)}}_{\text{NRPO 분자}}
= \underbrace{(L_{rw}\,\mathbf{r})_i}_{\text{정규화 라플라시안}}
= \underbrace{-\dot{r}^i\big|_{\dot{\mathbf{r}} = -L_{rw}\mathbf{r}}}_{\text{Consensus 동역학}}
$$

NRPO가 "이웃 평균과 나의 차이"를 어드밴티지로 쓰는 것은:
- 수학적으로는 **그래프 신호의 1-hop Laplacian 필터링**
- 제어 이론적으로는 **consensus 동역학의 RL 버전**
- 학습 신호로는 **팀 내 상대 기여 측정**

세 해석이 동일한 수식 $(r^i - \mu^{\mathcal{N}(i)})$에서 만난다.

---

## 다음 단계

- `docs/graph-laplacian-intuition.md` — 라플라시안 직관 (스펙트럼, Fiedler value, connectivity)
- `docs/nrpo-research-proposal.md` §3 — 가설 H3: Fiedler value와 학습 속도 상관
- `docs/m2grpo-group-definition-explained.md` §7-3 — 이 증명의 요약 버전 (맥락 참고)
