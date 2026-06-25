# NRPO ↔ Graph Laplacian ↔ Consensus 동역학 — 전체 유도·증명

> **이 문서의 위치**: `docs/research-proposal.md` §4.1(명제, 요약 증명)·§4.2(Consensus 연결)를
> 전체 증명으로 풀어 쓴 자기완결적 보강 노트. 기존 `docs/nrpo-laplacian-proof.md`의
> 골격을 (a) 각 수식의 근거, (b) 분자→전체 어드밴티지의 정직한 범위,
> (c) 스펙트럼(고역통과 필터) 해석, (d) Consensus 수렴·Fiedler·Signal Degradation 연결로 확장한다.

---

## 0. 명제 한눈에 보기

비가중치(unweighted)·무향(undirected) 이웃 그래프에서, NRPO 어드밴티지(Advantage)의 **분자**는
정규화 Random-Walk 라플라시안 $L_{rw}$를 보상 벡터(reward vector)에 적용한 결과와 **정확히 동치**다.

$$
\boxed{\;r^i_{j,t} - \mu^{\mathcal{N}(i)}_{j,t} \;=\; \big(L_{rw}\,\mathbf{r}_{j,t}\big)_i\;}
\qquad L_{rw} = I - D^{-1}A
$$

그리고 이 양은 연속시간 Consensus 동역학 $\dot{\mathbf{x}} = -L_{rw}\mathbf{x}$가 **줄이려는 양**($-\dot{x}_i$)과
같은 구조다. 즉 한 수식에서 **세 해석**이 만난다.

$$
\underbrace{r^i - \mu^{\mathcal{N}(i)}}_{\text{① NRPO 분자 / 상대 기여}}
\;=\;
\underbrace{(L_{rw}\,\mathbf{r})_i}_{\text{② 그래프 신호의 1-hop 필터링}}
\;=\;
\underbrace{-\,\dot{r}^i\big|_{\dot{\mathbf{r}}=-L_{rw}\mathbf{r}}}_{\text{③ Consensus 동역학}}
$$

> **정직한 범위 (먼저 못 박음)**: 동치는 어드밴티지의 **분자에만** 성립한다.
> 전체 어드밴티지 $A^i = (r^i-\mu^{\mathcal{N}(i)})/(\sigma^{\mathcal{N}(i)}+\epsilon)$의 **분모**는
> 라플라시안의 일부가 아니라 노드별(node-wise) 데이터 의존 정규화다(§4). 이 구분은
> "NRPO = 라플라시안 그 자체"라는 과장을 피하기 위해 논문 전체에서 유지한다.

---

## 1. 셋업 — 그래프, 보상 벡터, 기호

에이전트 집합 $V=\{1,\dots,N\}$과 이웃 관계 엣지 집합 $E$로 그래프 $G=(V,E)$를 정의한다.
어떤 step·환경에서의 보상만 다루므로 환경·step 인덱스 $(j,t)$는 §1–§5에서 생략한다(필요할 때 복원).

**가정 (A1) 비가중치**: 엣지에 가중치가 없다. $A_{ik}\in\{0,1\}$.
**가정 (A2) 무향**: $A_{ik}=A_{ki}$. → $A=A^\top$.
(A1·A2의 완화는 §8에서 다룬다.)

| 기호 | 정의 | 비고 |
|------|------|------|
| $\mathcal{N}(i)$ | 이웃 집합 $=\{k:(i,k)\in E\}$ | 자기 자신 제외 |
| $d_i$ | 차수(degree) $=\lvert\mathcal{N}(i)\rvert$ | (A1) 하에서 이웃 **개수**와 같음 |
| $A\in\mathbb{R}^{N\times N}$ | 인접 행렬(adjacency): $A_{ik}=1\iff k\in\mathcal{N}(i)$ | (A2)로 대칭 |
| $D\in\mathbb{R}^{N\times N}$ | 차수 행렬: $D=\mathrm{diag}(d_1,\dots,d_N)$ | 가역 ⟺ 고립 노드 없음 |
| $\mathbf{r}\in\mathbb{R}^N$ | 보상 벡터: $r_i=$ 에이전트 $i$의 즉시 보상(immediate reward) | $\mathbf{r}=(r_1,\dots,r_N)^\top$ |
| $\mu^{\mathcal{N}(i)}$ | 이웃 즉시 보상 **평균** $=\frac{1}{d_i}\sum_{k\in\mathcal{N}(i)} r_k$ | NRPO baseline |
| $\sigma^{\mathcal{N}(i)}$ | 이웃 즉시 보상 **표준편차** | NRPO 분모(라플라시안 아님) |
| $\mathbf{1}$ | 모든 원소가 1인 벡터 | $\mathbf{1}=(1,\dots,1)^\top$ |

**전제 (A3) 고립 노드 없음**: 모든 $i$에서 $d_i\ge 1$ → $D^{-1}$ 존재. (full graph에서는 $d_i=N-1\ge1$.)

---

## 2. 세 가지 라플라시안과 "왜 하필 $L_{rw}$인가"

라플라시안은 한 종류가 아니다. NRPO의 **평균(mean) baseline**에 정확히 대응하는 것이 어느 것인지가 핵심이다.

### 2.1 정의

$$
\underbrace{L = D - A}_{\text{비정규화 / combinatorial}},\qquad
\underbrace{L_{rw} = D^{-1}L = I - D^{-1}A}_{\text{random-walk 정규화}},\qquad
\underbrace{L_{sym} = D^{-1/2}LD^{-1/2} = I - D^{-1/2}AD^{-1/2}}_{\text{대칭 정규화}}
$$

원소 표현(이게 증명에서 직접 쓰인다):

$$
(L_{rw})_{ik} =
\begin{cases}
1 & i=k\\[2pt]
-\dfrac{1}{d_i} & k\in\mathcal{N}(i)\\[4pt]
0 & \text{그 외}
\end{cases}
\qquad\Longleftrightarrow\qquad
L_{rw} = I - P,\quad P:=D^{-1}A
$$

### 2.2 핵심 관찰 — 이웃 평균 연산자 = Random-Walk 전이 행렬 $P$

$P=D^{-1}A$는 **행 확률(row-stochastic) 행렬**이다. 행 $i$의 합이

$$
\sum_{k=1}^N P_{ik}=\frac{1}{d_i}\sum_{k=1}^N A_{ik}=\frac{d_i}{d_i}=1
$$

이고, 그 $i$번째 성분이 곧 이웃 평균이다:

$$
(P\mathbf{r})_i=\frac{1}{d_i}\sum_{k=1}^N A_{ik}\,r_k=\frac{1}{d_i}\sum_{k\in\mathcal{N}(i)} r_k=\mu^{\mathcal{N}(i)}.
$$

> **근거**: $A_{ik}=1$인 것은 정확히 $k\in\mathcal{N}(i)$일 때뿐이므로(가정 A1), 합의 비영(非零) 항은
> 이웃에 한정되고, $\sum_k A_{ik}=d_i$로 나눈 것이 산술 평균이다.

따라서 NRPO 분자는 "원래 값 − 이웃으로의 한 발 이동 평균"이며, 이는 정확히 $I-P=L_{rw}$의 작용이다.

### 2.3 왜 $L$이나 $L_{sym}$이 아니라 $L_{rw}$인가

| 라플라시안 | $(\,\cdot\,\mathbf{r})_i$ | NRPO **평균** baseline과의 관계 |
|---|---|---|
| $L=D-A$ | $d_i\big(r^i-\mu^{\mathcal{N}(i)}\big)$ | 차수 $d_i$**배 스케일** — 동치 아님(정규화 누락) |
| $L_{sym}$ | $r_i - \frac{1}{\sqrt{d_i}}\sum_k \frac{A_{ik}}{\sqrt{d_k}}r_k$ | **가중 평균**(차수 비대칭 가중) — 산술평균 아님 |
| $\mathbf{L_{rw}}$ | $r^i-\mu^{\mathcal{N}(i)}$ | **정확히 동치** ✔ |

NRPO가 쓰는 baseline은 **이웃의 균등(uniform) 산술평균**이다. 균등 평균을 만들어내는 정규화는
"행을 차수로 나누는" $D^{-1}$ 뿐이므로, 대응하는 라플라시안은 유일하게 $L_{rw}$다.
($L$은 정규화가 없어 $d_i$배만큼 어긋나고, $L_{sym}$은 양쪽을 $\sqrt{d}$로 나눠 *가중* 평균이 된다.)

---

## 3. 명제 4.1 — 전체 증명 (각 단계 근거 포함)

> **명제 4.1.** 가정 (A1)–(A3) 하에서, 모든 $i\in V$와 임의의 $\mathbf{r}\in\mathbb{R}^N$에 대해
> $$\big(L_{rw}\,\mathbf{r}\big)_i = r^i - \mu^{\mathcal{N}(i)}.$$

**Step 0 — 무엇을 보일지.** 좌변은 행렬-벡터 곱의 한 성분, 우변은 "자기 보상 − 이웃 평균".
좌변을 정의대로 전개해 우변과 글자 그대로 같아짐을 보인다.

**Step 1 — 행렬-벡터 곱의 성분 전개.**

$$
\big(L_{rw}\,\mathbf{r}\big)_i=\sum_{k=1}^{N}(L_{rw})_{ik}\,r_k.
$$

*근거*: 행렬-벡터 곱의 정의 $(M\mathbf{r})_i=\sum_k M_{ik}r_k$. 아직 어떤 가정도 쓰지 않은 항등식이다.

**Step 2 — 인덱스 $k$를 세 부류로 쪼갠다.** $k=i$(대각), $k\in\mathcal{N}(i)$(이웃), 그 외(비이웃·비자기).

$$
\big(L_{rw}\,\mathbf{r}\big)_i
=\underbrace{(L_{rw})_{ii}\,r_i}_{k=i}
+\underbrace{\sum_{k\in\mathcal{N}(i)}(L_{rw})_{ik}\,r_k}_{k\in\mathcal{N}(i)}
+\underbrace{\sum_{\substack{k\notin\mathcal{N}(i)\\ k\neq i}}(L_{rw})_{ik}\,r_k}_{\text{그 외}}.
$$

*근거*: $\{1,\dots,N\}$이 이 세 부류로 서로소(disjoint)하게 분할되므로 합을 나눠 써도 값이 보존된다.

**Step 3 — $(L_{rw})_{ik}$의 정의(§2.1)를 부류별로 대입.**

- 대각 $k=i$: $(L_{rw})_{ii}=1$.
- 이웃 $k\in\mathcal{N}(i)$: $(L_{rw})_{ik}=-\tfrac{1}{d_i}$.
- 그 외: $(L_{rw})_{ik}=0$.

$$
\big(L_{rw}\,\mathbf{r}\big)_i
= 1\cdot r_i \;+\; \sum_{k\in\mathcal{N}(i)}\Big(-\frac{1}{d_i}\Big) r_k \;+\; 0.
$$

*근거*: 세 번째 항은 비이웃 원소가 0이라 통째로 사라진다(이게 "1-hop", 즉 한 칸 이웃만 반영되는 이유).

**Step 4 — 상수 $-\tfrac{1}{d_i}$를 합 밖으로.**

$$
\big(L_{rw}\,\mathbf{r}\big)_i
= r_i - \frac{1}{d_i}\sum_{k\in\mathcal{N}(i)} r_k.
$$

*근거*: $\tfrac{1}{d_i}$는 합 인덱스 $k$에 무관한 상수이므로 분배법칙으로 빼낼 수 있다.

**Step 5 — 차수 = 이웃 개수 (가정 A1).**

$$
d_i=\lvert\mathcal{N}(i)\rvert
\;\Longrightarrow\;
\big(L_{rw}\,\mathbf{r}\big)_i
= r_i - \frac{1}{\lvert\mathcal{N}(i)\rvert}\sum_{k\in\mathcal{N}(i)} r_k.
$$

*근거*: 비가중치 그래프에서 차수 $d_i=\sum_k A_{ik}$는 1의 개수, 즉 이웃 수와 같다. (가중치 그래프라면
여기서 어긋나며 §8에서 가중 평균으로 일반화된다.)

**Step 6 — 이웃 평균의 정의 대입 → 결론.**

$$
\mu^{\mathcal{N}(i)}=\frac{1}{\lvert\mathcal{N}(i)\rvert}\sum_{k\in\mathcal{N}(i)} r_k
\;\Longrightarrow\;
\boxed{\;\big(L_{rw}\,\mathbf{r}\big)_i = r^i - \mu^{\mathcal{N}(i)}\;}
\qquad\blacksquare
$$

### 3.1 별해 — 비정규화 $L$에서 한 줄로

$$
(L\mathbf{r})_i=((D-A)\mathbf{r})_i=d_i r_i-\sum_{k\in\mathcal{N}(i)}r_k=d_i\Big(r_i-\mu^{\mathcal{N}(i)}\Big)
\;\Longrightarrow\;
r_i-\mu^{\mathcal{N}(i)}=\frac{1}{d_i}(L\mathbf{r})_i=(D^{-1}L\mathbf{r})_i=(L_{rw}\mathbf{r})_i.
$$

→ $L$과 $L_{rw}$는 같은 구조를 공유하고, $L_{rw}$는 그것을 차수로 정규화해 *스케일 1*로 맞춘 버전이다.

### 3.2 벡터 형태 (전 노드 동시)

성분별 동치를 모든 $i$에 대해 쌓으면:

$$
\boxed{\;\mathbf{r}-P\mathbf{r}=L_{rw}\mathbf{r}\;,\qquad (P\mathbf{r})_i=\mu^{\mathcal{N}(i)}\;}
$$

즉 "보상 벡터에서 이웃-평균 성분을 뺀 것"이 곧 라플라시안 필터링 결과다.

---

## 4. 분자에서 전체 어드밴티지로 — 정직한 범위

§3은 어드밴티지의 **분자**만 다뤘다. 전체 NRPO 어드밴티지는

$$
A^i = \frac{r^i-\mu^{\mathcal{N}(i)}}{\sigma^{\mathcal{N}(i)}+\epsilon}
= \frac{(L_{rw}\mathbf{r})_i}{\sigma^{\mathcal{N}(i)}+\epsilon}.
$$

이를 벡터로 쓰면, $S:=\mathrm{diag}\big(\sigma^{\mathcal{N}(1)}+\epsilon,\dots,\sigma^{\mathcal{N}(N)}+\epsilon\big)$에 대해

$$
\boxed{\;\mathbf{A}=S^{-1}L_{rw}\,\mathbf{r}\;}
$$

| 구성요소 | 정체 | 라플라시안인가? |
|---|---|---|
| 분자 $r^i-\mu^{\mathcal{N}(i)}$ | $L_{rw}$의 1-hop 필터링(§3) | **예 — 정확히 동치** |
| 분모 $\sigma^{\mathcal{N}(i)}+\epsilon$ | 이웃 보상 **산포**에 의한 노드별 정규화 | **아니오** — 데이터 의존, $\mathbf{r}$에 비선형 |

따라서 전체 어드밴티지는 "**라플라시안 필터에 노드별 스케일 $S^{-1}$을 곱한 것**"이다.
$S^{-1}$은 $\mathbf{r}$의 *2차 통계*(이웃 분산)에 의존하므로 라플라시안 같은 *선형 그래프 연산자*가 아니며,
바로 이 비선형 정규화가 §7.2의 **Signal Degradation**(분모 붕괴) 원천이다.

> 이 한정은 의도된 것이다. 동치 주장을 "분자"로 좁게 유지해야 (i) 증명이 정확하고
> (ii) 분모가 만드는 불안정성을 별개의 *발견*으로 정직하게 분리할 수 있다.

---

## 5. 스펙트럼 해석 — "$L_{rw}$는 합의(DC) 성분을 제거하는 고역통과 필터"

동치를 *연산자 관점*에서 보면 "baseline 제거"가 무엇을 의미하는지가 정확해진다.

### 5.1 고유구조 (eigenstructure)

$L_{rw}=I-P$, $P=D^{-1}A$. $P$는 대칭 행렬 $D^{-1/2}AD^{-1/2}$와 닮음(similar)이므로 고윳값이 **실수**이고
$[-1,1]$에 있으며, 최대 고윳값 $1$의 고유벡터는 $\mathbf{1}$이다($P\mathbf{1}=\mathbf{1}$, 행 확률성). 따라서

$$
L_{rw}\mathbf{1}=(I-P)\mathbf{1}=\mathbf{0},\qquad
\text{고윳값}\;\;0=\lambda_1\le\lambda_2\le\cdots\le\lambda_N\le 2.
$$

- $\lambda_1=0$, 고유벡터 $\mathbf{1}$ → **합의(consensus)·DC 성분**. 연결 그래프면 단순(simple) 고윳값.
- $\lambda_2>0$ → **Fiedler value**(대수적 연결도). 클수록 그래프가 잘 연결됨(§6.3, H3).

### 5.2 필터로서의 작용

$\mathbf{r}$을 $L_{rw}$의 (우)고유벡터 $\{w_m\}$로 전개하면 $\mathbf{r}=\sum_m c_m w_m$, $w_1\propto\mathbf{1}$이고

$$
L_{rw}\mathbf{r}=\sum_{m=1}^N \lambda_m\,c_m\,w_m
=\underbrace{0\cdot c_1 w_1}_{\text{합의 성분 제거}}+\sum_{m\ge2}\lambda_m c_m w_m.
$$

→ $\lambda_1=0$인 **상수(모두 같은 보상) 성분은 완전히 소거**되고, 이웃 간 *차이가 큰* 고주파 성분은
그대로(혹은 $\lambda_m$배로) 통과한다. 이것이 "**고역통과 그래프 필터(high-pass graph filter)**"다.

> **"baseline 제거"의 정확한 의미**: 어드밴티지에서 빼는 baseline은 단순한 상수가 아니라
> **그래프의 합의 부분공간 $\mathrm{span}(\mathbf{1})$으로의 사영**이다. 팀 전체에 공통인 보상(공통 운(運))은
> $\lambda_1=0$ 모드라 제거되고, 에이전트 $i$가 *이웃과 다르게* 잘/못한 부분만 학습 신호로 남는다.
> → "상대 기여(relative credit)"가 수식적으로 정의된다.

---

## 6. 명제 4.2 — Consensus 동역학 연결 (전체)

### 6.1 연속시간 Consensus 동역학

다중 에이전트 합의 프로토콜의 표준형:

$$
\dot{\mathbf{x}}=-L\,\mathbf{x}
\quad\Longrightarrow\quad
\dot{x}_i=-(L\mathbf{x})_i=-\Big(d_i x_i-\sum_{k\in\mathcal{N}(i)}x_k\Big)=-d_i\big(x_i-\mu^{\mathcal{N}(i)}_x\big).
$$

차수 정규화($L_{rw}$, 또는 시간 스케일을 $d_i$로 나눈 형태)를 쓰면 스케일 $d_i$가 빠진다:

$$
\boxed{\;\dot{\mathbf{x}}=-L_{rw}\,\mathbf{x}\;\Longrightarrow\;\dot{x}_i=-\big(x_i-\mu^{\mathcal{N}(i)}_x\big)\;}
$$

*의미*: 각 에이전트는 "**자기 값을 이웃 평균 쪽으로**" 끌어당겨진다. 모두가 그렇게 움직이면 전체가 한 값으로 수렴한다.

### 6.2 수렴 — 어디로, 얼마나 빨리

해는 행렬지수로 $\mathbf{x}(t)=e^{-L_{rw}t}\mathbf{x}(0)=\sum_m e^{-\lambda_m t}c_m w_m$. 따라서

- $\lambda_m>0$ 모드는 $e^{-\lambda_m t}$로 **감쇠**.
- $\lambda_1=0$ 모드($\mathbf{1}$ 방향)만 살아남아 $\mathbf{x}(\infty)=c_1\mathbf{1}$ = **합의 상태**(모두 같은 값).
- **수렴 속도**는 가장 느리게 죽는 비합의 모드, 즉 $e^{-\lambda_2 t}$가 지배 → **Fiedler value $\lambda_2$가 클수록 빠른 합의**.

### 6.3 삼각 동치 (NRPO ↔ 라플라시안 ↔ Consensus)

§3의 동치 $r^i-\mu^{\mathcal{N}(i)}=(L_{rw}\mathbf{r})_i$에 $\mathbf{x}=\mathbf{r}$을 대입하면, $\dot{\mathbf{r}}=-L_{rw}\mathbf{r}$일 때

$$
\dot{r}_i=-(L_{rw}\mathbf{r})_i=-\big(r_i-\mu^{\mathcal{N}(i)}\big)
\;\Longrightarrow\;
-\dot{r}_i=(L_{rw}\mathbf{r})_i=r_i-\mu^{\mathcal{N}(i)}.
$$

$$
\therefore\quad
\underbrace{r^i-\mu^{\mathcal{N}(i)}}_{\text{NRPO 분자}}
=\underbrace{(L_{rw}\mathbf{r})_i}_{\text{라플라시안 필터링}}
=\underbrace{-\dot{r}^i\big|_{\dot{\mathbf{r}}=-L_{rw}\mathbf{r}}}_{\text{Consensus가 줄이려는 양}}.
$$

*해석*: NRPO가 "이웃 평균보다 더 받은 만큼 강화"하는 학습 신호는, consensus 동역학이
"이웃 평균으로 수렴시키려고 미는 힘"과 **부호 빼고 같은 양**이다.

### 6.4 이산(discrete)·gradient 관점 — 한 발 더

연속 동역학을 step size $\eta$로 전진 오일러(forward Euler) 이산화하면

$$
\mathbf{r}^{(+)}=\mathbf{r}-\eta\,L_{rw}\mathbf{r}=(I-\eta L_{rw})\mathbf{r}.
$$

NRPO의 정책 갱신은 보상을 직접 평균내는 게 아니라, $\nabla_\theta\log\pi_\theta(a^i\mid s^i)$에
어드밴티지 $A^i\propto(L_{rw}\mathbf{r})_i$를 곱해 올린다. 즉 **상태 공간의 평균화가 아니라,
정책 파라미터 공간에서 "이웃 대비 초과 보상" 방향으로의 gradient ascent**다.
consensus는 *상태*를, NRPO는 *정책*을 합의 신호로 민다 — 같은 $L_{rw}$ 구조, 다른 작용 대상.

---

## 7. 의미와 의의

### 7.1 Novelty 근거 — "PPO를 GRPO로 갈아끼움"과의 결정적 차이

NRPO baseline이 $L_{rw}\mathbf{r}$과 동치라는 사실은, 그룹 정의를 "이웃"으로 바꾼 선택이 **임의의 트릭이 아니라
formation 제어 30년의 consensus 이론과 같은 수학적 대상**임을 보인다. 어드밴티지 baseline이
*그래프 합의 연산자*라는 점이 알고리즘적 novelty의 이론적 앵커(anchor)다.

### 7.2 Signal Degradation을 *예측*한다 (이론 ↔ 실험 연결)

라플라시안 관점은 본 프로젝트의 핵심 실험 발견(Signal Degradation)을 **수식으로 예고**한다.

- 정책이 좋아져 formation이 유지되면 이웃 보상이 서로 같아진다 → $\mathbf{r}\to c\,\mathbf{1}$, 즉 **합의 부분공간**으로.
- 그러면 분자 $(L_{rw}\mathbf{r})_i\to 0$ ($\mathbf{1}\in\ker L_{rw}$, §5.1). *신호 성분*이 라플라시안 커널로 빨려든다.
- 동시에 분모 $\sigma^{\mathcal{N}(i)}\to 0$. 어드밴티지는 $0/0$ 꼴이 된다.
- z-score는 스케일 불변이라 *방향이 남은* 미세 확률 노이즈가 $1/(\sigma+\epsilon)$로 **증폭**된다
  (실측: 이웃 σ 100× 감소에도 $\lvert A\rvert$는 $O(1)$ 유지, 증폭계수 약 3.6× — `docs/sd_metrics.md`).

> 정리: **신호는 커널로 붕괴(numerator→0), 노이즈는 분모 붕괴로 증폭($1/\sigma$)** → 정책 drift.
> 라플라시안 동치는 이 붕괴가 "합의에 도달하면 필연"임을 설명하고, 분모(=라플라시안이 아닌 부분)가
> 증폭의 주범임을 분리해 보여준다(§4의 정직한 범위 한정이 여기서 값을 한다).

### 7.3 Fiedler value·이웃 수와 drift — N=7 결과를 설명

§6.2에서 합의 속도는 $\lambda_2$(Fiedler)가 지배한다. 이웃을 늘리면(예: full graph에서 $N$↑) 그래프 연결도가
높아져 $\lambda_2$가 커지고 **합의가 더 빨리** 일어난다. consensus 제어에서는 장점이지만, NRPO에서는
"이웃 보상이 더 빨리 같아짐 → $\sigma\to0$ **조기** 도달 → Signal Degradation **조기** 시작"을 뜻한다.
이는 실험에서 관측된 **N=5→N=7 정점 성능 포화 + drift 증가**(`CLAUDE.md` H3 곡선)와 정성적으로 일치한다.

| 양 | consensus 제어 해석 | NRPO 학습 해석 |
|---|---|---|
| $\lambda_2$↑ (이웃·연결도↑) | 빠른 합의(좋음) | $\sigma$ 빠른 붕괴 → drift **조기**(나쁨) |
| $\lambda_1=0$ 모드 | 보존되는 합의 값 | 어드밴티지에서 제거되는 공통 baseline |

> H3은 따라서 단순한 "$\lambda_2$↑ → 빠른 수렴"이 아니라, **연결도가 성능과 안정성에 상충하는**
> 비단조(non-monotone) 관계임을 시사한다. (정량 인과는 학습-시점 곡선 A3b로 검증 예정.)

### 7.4 학습 신호의 의미 — 팀 내 상대 기여

세 줄 요약:
- **수학적으로**: 그래프 신호의 1-hop 고역통과 라플라시안 필터링(§5).
- **제어 이론적으로**: consensus 동역학이 줄이려는 편차의 RL 버전(§6).
- **학습 신호로는**: 공통 운(common luck, $\lambda_1$ 모드)을 제거하고 **이웃 대비 초과 기여만** 강화(§5.2).

---

## 8. 전제·한계와 일반화

### 8.1 가정의 역할 정리

| 가정 | 증명에서 쓰인 곳 | 깨지면 |
|---|---|---|
| (A1) 비가중치 | Step 5 ($d_i=\lvert\mathcal{N}(i)\rvert$) | 가중 평균으로 일반화(§8.2) |
| (A2) 무향 | $A=A^\top$, $L_{rw}$ 실고윳값·스펙트럼 해석 | $L_{rw}$ 비대칭, 동치는 유지·스펙트럼 논의 수정 |
| (A3) 고립 노드 없음 | $D^{-1}$ 존재 | $d_i=0$ 노드에서 정의 불가(이웃 없음) |

### 8.2 가중치/방향 그래프 일반화

가중 인접 $W$($W_{ik}\ge0$), $D=\mathrm{diag}(\sum_k W_{ik})$로 두면 $P=D^{-1}W$가 가중 평균을 주고
$L_{rw}=I-D^{-1}W$에 대해 동일하게

$$
(L_{rw}\mathbf{r})_i=r_i-\frac{1}{\sum_k W_{ik}}\sum_k W_{ik}r_k=r_i-\mu^{\mathcal{N}(i)}_{\text{(가중)}}.
$$

→ **동치 구조는 보존**되고 baseline만 균등 평균에서 가중 평균으로 바뀐다. k-NN 등 방향성 이웃이면
$A$가 비대칭이 되어 $L_{rw}$도 비대칭이지만, 성분별 증명(§3)은 그대로 성립한다(스펙트럼 해석만 복소수
고려 필요 → **검증 필요**).

### 8.3 핵심 한계 — 대수적 동치 ≠ RL 타당성 (행동 독립성)

§3 증명은 순수 **대수적**이다. 이웃 평균이 *편향 없는 baseline*이 되려면 추가 조건이 필요하다:

> $\mu^{\mathcal{N}(i)}_{j,t}$가 에이전트 $i$의 행동 $a^i_t$에 **독립**이어야 policy gradient가 불편(unbiased).

실제로 $i$의 행동은 이웃의 *다음* 상태·보상에 영향을 준다. 그러나 **동일 step의 즉시 보상** $r^k_{j,t}$는
직전 step $t-1$의 행동 결과이므로 $a^i_t$와 (근사적으로) 독립이다. NRPO가 "같은 step의 즉시 보상끼리"
비교하도록 설계된 것이 이 독립성 근사를 자연스럽게 충족시킨다. (엄밀한 불편성은 환경 동역학에 의존 →
**검증 필요**; 실험적으로는 step-level 신호가 episode-level보다 dense credit을 제공함을 §2.3에서 확인.)

---

## 9. 전체 흐름 요약 (한 화면)

$$
\begin{aligned}
&\textbf{동치(분자)}: && r^i-\mu^{\mathcal{N}(i)}=(L_{rw}\mathbf{r})_i=( (I-P)\mathbf{r})_i,\quad P=D^{-1}A \;\text{(이웃평균=RW전이)}\\[4pt]
&\textbf{전체 어드밴티지}: && \mathbf{A}=S^{-1}L_{rw}\mathbf{r},\quad S=\mathrm{diag}(\sigma^{\mathcal{N}(i)}+\epsilon)\;\text{← 분모는 라플라시안 아님}\\[4pt]
&\textbf{스펙트럼}: && L_{rw}\mathbf{1}=0,\;\; 0=\lambda_1\le\dots\le\lambda_N\le2;\;\; \text{합의(DC) 모드 제거 = 고역통과}\\[4pt]
&\textbf{Consensus}: && \dot{\mathbf{r}}=-L_{rw}\mathbf{r}\Rightarrow -\dot r_i=r_i-\mu^{\mathcal{N}(i)};\;\; \text{수렴속도} \sim e^{-\lambda_2 t}\\[4pt]
&\textbf{의의}: && \text{공통 운 제거→상대 기여; SD를 예측($\mathbf{r}\to c\mathbf 1\Rightarrow$ 분자→커널, 분모→0); H3 비단조성}
\end{aligned}
$$

---

## 다음 단계 / 관련 문서

- `docs/research-proposal.md` §4 — 이 문서가 풀어 쓴 원본 명제(요약본).
- `docs/nrpo-laplacian-proof.md` — 동치 증명 골격(짧은 버전).
- `docs/graph-laplacian-intuition.md` — 라플라시안 스펙트럼·Fiedler value 직관.
- `docs/sd_metrics.md` — Signal Degradation 노이즈 증폭 정량 증거(§7.2의 실측 근거).
- `docs/a3b-execution-plan.md` — 학습-시점 SD 인과 곡선(§7.3 비단조성 정량 검증) 계획.
- **검증 필요 항목**: (i) 방향성 이웃에서 $L_{rw}$ 스펙트럼(복소 고윳값) 해석, (ii) 이웃-평균 baseline의
  엄밀한 policy-gradient 불편성(환경 동역학 의존).
