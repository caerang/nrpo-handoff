# 학부 수학으로 오르는 길 — RL을 위한 수학 자습서

> 이 책자는 `rl-foundations-textbook.md`의 **부록 A "학부 수학 빠른 복습"**을 고등학교 수학 정도의 배경만 가진 독자가 혼자 따라올 수 있게 풀어 쓴 자료다. 부록의 7개 도구 (Gradient, Chain rule, 기댓값, Log-derivative trick, Gradient descent, Importance sampling, KL divergence)를 8개 장 + 부록으로 단계별로 다룬다.

---

## 머리말

### 누구를 위한 책자인가

- 고등학교 수학 (1변수 미분, 함수, 확률, 로그·지수, 벡터의 기초, 정적분의 기초)을 익혔지만 그 위로 더 가본 적은 없거나, 가본 지 너무 오래된 분
- 강화학습 (RL)을 공부하려는데 수식이 자꾸 막히는 분
- "다변수 미분", "기댓값", "log-derivative trick", "KL divergence" 같은 단어를 들으면 어렴풋한데 정확히는 모르는 분

### 어떻게 읽으면 좋은가

- 처음부터 순서대로. 뒤 장은 앞 장에 의존한다.
- 수식을 만나면 (1) 기호를 입으로 말해보고, (2) 직관 단락을 다시 읽고, (3) 예시를 손으로 풀어보기.
- 막혀도 그냥 다음 장으로 넘어가지 말기. 막힌 자리에서 한 번 더 읽고, 작은 예제로 확인 후 넘어가기.
- "다음 장과의 연결" 단락은 짧지만 중요 — 개념의 다리.

### 표기 약속

- 변수: $x, y, \theta$ 등 라틴/그리스 소문자.
- 벡터: 그냥 $x \in \mathbb{R}^d$ (차원 명시). 행벡터·열벡터 구분은 맥락에 맡김.
- 함수: $f, g, h$.
- 분포 (probability distribution): $p, q$.
- 1변수 미분: $\frac{df}{dx}$ 또는 $f'(x)$.
- 다변수 gradient: $\nabla f$.
- 기댓값: $\mathbb{E}[\cdot]$.
- 로그: $\log$는 **자연로그** (밑 $e$). 다른 밑은 $\log_2$, $\log_{10}$로 명시.
- 적분: 1변수 $\int_a^b f(x) dx$, 다변수 $\int f(x) dx$ (도메인은 맥락).

### 차례

- 0장. 출발점 — 가정하는 고등학교 수학
- 1장. 함수, 극한, 1변수 미분 복습
- 2장. 벡터, 내적, 노름 — 다변수 세계의 어휘
- 3장. 다변수 함수와 Gradient
- 4장. Chain Rule (연쇄 법칙)
- 5장. 적분, 확률, 기댓값
- 6장. 지수, 로그, 그리고 Log-Derivative Trick
- 7장. Gradient Descent
- 8장. Importance Sampling과 KL Divergence
- 부록 A. 자주 나오는 기호 사전
- 부록 B. 자주 헷갈리는 점

---

## 0장. 출발점 — 우리가 가진 도구들

이 책자가 **이미 안다고 가정**하는 고등학교 수학:

| 분야 | 가정 항목 |
|------|----------|
| 함수 | $f(x) = x^2$, $f(x) = \sin x$ 같은 1변수 함수의 의미. 그래프. |
| 1변수 미분 | 다항함수 미분 공식 $(d/dx)x^n = n x^{n-1}$. 접선의 기울기로서의 도함수. |
| 1변수 적분 | 정적분이 그래프 아래 면적이라는 사실. 부정적분의 기초. |
| 지수·로그 | $a^x$, $\log_a x$의 의미와 성질 ($\log(xy) = \log x + \log y$ 등). |
| 확률 | 사건, 확률, 독립. 이산 확률분포의 기댓값. |
| 벡터 | 2차원 벡터의 덧셈, 내적의 정의 ($\vec{a} \cdot \vec{b} = a_1 b_1 + a_2 b_2$). |

이 책자가 **가르칠** 것 (이 위에 쌓을 것):

- 다변수 함수와 편미분, gradient
- Chain rule의 다변수 일반화
- 연속 분포의 기댓값 (적분으로 표현)
- 자연로그 $e$의 의미와 log-derivative trick
- Gradient descent 알고리즘
- Importance sampling
- KL divergence

준비됐으면 1장으로.

---

## 1장. 함수, 극한, 1변수 미분 — 다시 펴 보기

### 1.1 동기

RL의 모든 학습은 결국 "어떤 함수를 어느 방향으로 조금 바꿀지" 결정하는 일이다. 그 "방향"의 정의가 미분이다. 1변수 미분을 단단히 다지면 다변수로 자연스럽게 확장할 수 있다.

### 1.2 함수, 다시 한 번

함수 $f: A \to B$는 집합 $A$의 원소 하나에 $B$의 원소 **딱 하나**를 대응시키는 규칙. 고등학교 정의 그대로지만, 본 책자에서는 함수를 자주 "입력을 출력으로 변환하는 기계"라는 시각으로 본다.

예: $f(x) = x^2 + 3x - 1$. 입력 $x = 2$일 때 $f(2) = 4 + 6 - 1 = 9$.

### 1.3 극한

$$\lim_{x \to a} f(x) = L$$

직관: "$x$를 $a$에 가까이 가져가면 $f(x)$가 $L$에 가까워진다."

(엄밀한 $\epsilon$-$\delta$ 정의는 본 책자에서 필요 없다.)

### 1.4 미분의 정의 (꼭 외우기)

함수 $f: \mathbb{R} \to \mathbb{R}$의 점 $x$에서의 **도함수 (derivative)**:

$$f'(x) := \lim_{h \to 0} \frac{f(x + h) - f(x)}{h}$$

**직관**: $x$를 아주 조금 ($h$) 옮겼을 때 $f$가 얼마나 변하는가의 비율. **기하**: 점 $(x, f(x))$에서 그래프에 그은 접선의 기울기.

### 1.5 핵심 공식 (외우기)

| 함수 | 도함수 |
|------|-------|
| $c$ (상수) | $0$ |
| $x^n$ | $n x^{n-1}$ |
| $e^x$ | $e^x$ |
| $\log x$ (자연로그) | $1/x$ |
| $\sin x$ | $\cos x$ |
| $\cos x$ | $-\sin x$ |

### 1.6 선형성과 곱의 법칙

**선형성**: $\frac{d}{dx}(af + bg) = af' + bg'$ (상수 $a, b$).

**곱의 법칙 (product rule)**: $\frac{d}{dx}(fg) = f'g + fg'$.

### 1.7 예시 — 손계산

$f(x) = x^3 \log x$의 도함수:

$$f'(x) = (3x^2)(\log x) + (x^3)\!\left(\frac{1}{x}\right) = 3x^2 \log x + x^2 = x^2(3\log x + 1)$$

연습: $g(x) = x e^x$. 답: $g'(x) = e^x + x e^x = (1 + x) e^x$.

### 1.8 직관 — 미분이 알려주는 것

$f'(x) > 0$이면 $f$가 그 점에서 **증가**, $f'(x) < 0$이면 **감소**, $f'(x) = 0$이면 **임계점** (극값 후보).

이 단순한 사실이 RL의 모든 학습 방향성의 출발점이다. "보상 함수가 증가하는 방향으로 정책 파라미터를 옮긴다" — 이 한 줄이 policy gradient.

### 1.9 다음 장과의 연결

지금까지는 1변수. 그러나 RL의 정책은 보통 수백만~수십억 개 파라미터를 가진다. 그래서 **다변수 함수**의 미분이 필요하다. 다변수 미분에 들어가기 전에, 다변수 세계의 어휘인 **벡터·내적·노름**을 먼저 정리해야 한다 (다음 장).

---

## 2장. 벡터, 내적, 노름 — 다변수 세계의 어휘

### 2.1 동기

신경망의 파라미터 $\theta$는 보통 수백만 개. 이 모든 파라미터를 한 글자로 묶어 다루는 도구가 **벡터**다. 미분을 다변수로 확장하려면 벡터 어휘가 필요하다.

### 2.2 벡터의 정의

**$d$차원 벡터**는 실수 $d$개의 순서쌍:

$$x = (x_1, x_2, \dots, x_d) \in \mathbb{R}^d$$

고등학교에서 다룬 2차원 벡터 $(a_1, a_2)$의 일반화일 뿐이다. $d$가 1000만이어도 같은 정의.

### 2.3 벡터의 기본 연산

**덧셈**: $x + y = (x_1 + y_1, \dots, x_d + y_d)$ (성분별).

**스칼라 곱**: $\alpha x = (\alpha x_1, \dots, \alpha x_d)$.

이 두 연산만으로 신경망 학습이 가능하다 (gradient descent가 본질적으로 벡터 덧셈 + 스칼라 곱).

### 2.4 내적 (Inner Product / Dot Product)

두 벡터 $x, y \in \mathbb{R}^d$의 **내적**:

$$\langle x, y \rangle := \sum_{i=1}^{d} x_i y_i = x_1 y_1 + x_2 y_2 + \dots + x_d y_d$$

또는 $x \cdot y$로 표기. 결과는 **하나의 실수**.

**기하적 의미**: 두 벡터의 길이와 그 사이 각도 $\theta$로 표현 가능.

$$\langle x, y \rangle = \|x\| \cdot \|y\| \cdot \cos\theta$$

여기서 $\|x\|$는 노름 (다음 절).

특히 **수직 (orthogonal)**일 때 ($\theta = 90°$) 내적은 0.

### 2.5 노름 (Norm) — 벡터의 길이

벡터의 **유클리드 노름 (Euclidean norm) / 크기**:

$$\|x\| := \sqrt{\langle x, x \rangle} = \sqrt{x_1^2 + x_2^2 + \dots + x_d^2}$$

고등학교에서 배운 2차원 거리 공식 $\sqrt{x_1^2 + x_2^2}$의 일반화.

### 2.6 예시 — 손계산

$x = (1, 2, 2)$, $y = (3, 0, -1)$.

- $\langle x, y \rangle = 1 \cdot 3 + 2 \cdot 0 + 2 \cdot (-1) = 3 + 0 - 2 = 1$.
- $\|x\| = \sqrt{1 + 4 + 4} = 3$.
- $\|y\| = \sqrt{9 + 0 + 1} = \sqrt{10}$.
- 두 벡터 사이 각도: $\cos\theta = \langle x,y \rangle / (\|x\|\|y\|) = 1/(3\sqrt{10}) \approx 0.105$ → $\theta \approx 84°$.

### 2.7 직관 — 내적이 측정하는 것

**내적은 두 벡터가 "얼마나 같은 방향을 보고 있는가"를 측정한다.**

- $\langle x, y \rangle > 0$: 비슷한 방향.
- $\langle x, y \rangle = 0$: 수직 (서로 무관).
- $\langle x, y \rangle < 0$: 반대 방향.

이 직관이 다음 장의 "gradient가 가장 가파른 방향"이라는 사실의 토대.

### 2.8 다음 장과의 연결

벡터 어휘를 갖췄으니 다변수 함수의 미분 (편미분, gradient)으로 넘어간다. Gradient는 결국 "여러 편미분을 한 벡터로 묶은 것"이다.

---

## 3장. 다변수 함수와 Gradient

### 3.1 동기

신경망의 손실 함수 $\mathcal{L}: \mathbb{R}^d \to \mathbb{R}$는 수백만 개 파라미터의 함수. "손실을 줄이려면 어느 방향으로 조금 옮길까?"를 답하는 도구가 **gradient**다.

### 3.2 다변수 함수란

$$f: \mathbb{R}^d \to \mathbb{R}$$

입력은 벡터 $x = (x_1, \dots, x_d)$, 출력은 실수 하나.

예: $f(x_1, x_2) = x_1^2 + 3 x_1 x_2 + x_2^2$. 입력 $(1, 2)$일 때 $f(1, 2) = 1 + 6 + 4 = 11$.

### 3.3 편미분 (Partial Derivative)

다른 변수는 **상수처럼 취급**하고, 한 변수에 대해서만 1변수 미분.

$$\frac{\partial f}{\partial x_i}(x) := \lim_{h \to 0} \frac{f(x_1, \dots, x_i + h, \dots, x_d) - f(x_1, \dots, x_i, \dots, x_d)}{h}$$

핵심: **다른 변수는 잠깐 잊고, $x_i$에 대해 1변수 미분처럼.** 단지 표기에 $\partial$ 기호 ("라운드 d", "del")를 쓴다.

### 3.4 예시 — 손계산

$f(x_1, x_2) = x_1^2 + 3 x_1 x_2 + x_2^2$.

$x_2$를 상수처럼 보고 $x_1$로 미분:

$$\frac{\partial f}{\partial x_1} = 2 x_1 + 3 x_2 + 0 = 2 x_1 + 3 x_2$$

$x_1$을 상수로, $x_2$로 미분:

$$\frac{\partial f}{\partial x_2} = 0 + 3 x_1 + 2 x_2 = 3 x_1 + 2 x_2$$

연습: $g(x, y) = x e^y + \log(x^2 + 1)$. 답: $\partial g/\partial x = e^y + 2x/(x^2+1)$, $\partial g/\partial y = x e^y$.

### 3.5 Gradient 정의

**Gradient**는 모든 편미분을 한 벡터로 묶은 것:

$$\nabla f(x) := \left(\frac{\partial f}{\partial x_1}(x), \frac{\partial f}{\partial x_2}(x), \dots, \frac{\partial f}{\partial x_d}(x)\right)^\top$$

(전치 $^\top$는 보통 열벡터로 쓴다는 표시. 본 책자에서는 행/열 구분 없이 다룸.)

위 §3.4 예에서: $\nabla f(x_1, x_2) = (2x_1 + 3x_2,\ 3x_1 + 2x_2)$.

### 3.6 Gradient의 기하적 의미 — 가장 중요

**$\nabla f(x)$는 점 $x$에서 $f$가 가장 빠르게 증가하는 방향을 가리키는 벡터다.**

이게 왜 그런가? 다음 §3.7에서 보여주겠다.

**$-\nabla f(x)$는 가장 빠르게 감소하는 방향**. 손실 함수를 최소화하려면 매번 $-\nabla \mathcal{L}$ 방향으로 한 걸음씩 — 이게 **gradient descent** (7장).

### 3.7 왜 gradient가 "가장 가파른 방향"인가 — 유도

점 $x$에서 단위 벡터 $u$ 방향으로 아주 조금 ($h$만큼) 움직였을 때, $f$의 변화량을 1차 근사하면:

$$f(x + hu) \approx f(x) + h \cdot (\nabla f(x) \cdot u)$$

(이건 다변수 Taylor 전개의 첫 항. 고등학교 1변수 Taylor의 일반화.)

변화율 = $h \cdot (\nabla f \cdot u) / h = \nabla f \cdot u$.

이걸 **$u$에 대해 최대화**하고 싶다 (단위 벡터 조건 $\|u\| = 1$ 하에서).

§2.4의 내적 표현: $\nabla f \cdot u = \|\nabla f\| \cdot \|u\| \cos\theta = \|\nabla f\| \cos\theta$.

$\cos\theta$의 최댓값은 1, 그때 $\theta = 0$ — 즉 **$u$가 $\nabla f$와 같은 방향**일 때.

따라서 gradient 방향이 가장 가파른 증가 방향. ∎

### 3.8 등고선 (Contour Lines)

$f(x_1, x_2) = c$를 만족하는 $(x_1, x_2)$들의 집합 (수치는 $c$에 따라). 지도의 등고선과 같은 개념.

**핵심 사실**: gradient는 등고선에 수직.

**왜?**: 등고선 위에서 움직이면 $f$가 변하지 않는다 ($\Delta f = 0$). 그런데 등고선 접선 방향 $v$에 대해 $\Delta f \approx \nabla f \cdot v$. $\Delta f = 0 \Rightarrow \nabla f \cdot v = 0 \Rightarrow$ gradient ⊥ 접선.

### 3.9 함정

**함정 1**: $\nabla f$는 벡터다. 스칼라가 아니다. 차원이 $d$.

**함정 2**: 편미분 표기 헷갈림. $\partial f / \partial x_i$의 의미는 "$x_i$만 변할 때 $f$의 변화율".

**함정 3**: gradient는 점마다 다르다. $\nabla f(x_1)$과 $\nabla f(x_2)$는 일반적으로 다른 벡터.

### 3.10 다음 장과의 연결

복잡한 함수를 미분할 때 모든 함수가 다항식의 합은 아니다. 신경망은 함수의 **합성** ($f \circ g \circ h \circ \cdots$). 합성 함수의 미분 규칙이 **chain rule** — 신경망 backpropagation의 본질.

---

## 4장. Chain Rule (연쇄 법칙)

### 4.1 동기

신경망 = 단순 함수들의 **합성 (composition)**. 예: 입력 → 선형변환 → 활성화 → 선형변환 → 활성화 → … → 출력. 각 층은 단순하지만 전체는 깊은 합성. 이 깊은 합성을 미분하는 도구가 chain rule.

### 4.2 1변수 chain rule (고등학교 복습)

$f(g(x))$의 미분:

$$\frac{d}{dx} f(g(x)) = f'(g(x)) \cdot g'(x)$$

또는 라이프니츠 표기:

$$\frac{df}{dx} = \frac{df}{dg} \cdot \frac{dg}{dx}$$

**직관**: $x$가 조금 변하면 $g$가 $g'(x)$배만큼 변한다. 그 변한 $g$가 $f$를 $f'(g)$배 변하게 한다. 두 비율의 곱이 전체 비율.

### 4.3 1변수 예시

$h(x) = (x^2 + 1)^3$. $g(x) = x^2 + 1$, $f(g) = g^3$로 보면:

- $f'(g) = 3g^2$
- $g'(x) = 2x$
- $h'(x) = 3(x^2+1)^2 \cdot 2x = 6x(x^2+1)^2$.

### 4.4 다변수 chain rule (스칼라 출력의 합성)

가장 자주 쓰는 형태: $f: \mathbb{R}^d \to \mathbb{R}$이고 입력이 다른 함수의 출력.

$x = (x_1, \dots, x_d)$가 $t \in \mathbb{R}$의 함수: $x_i = x_i(t)$. 그러면 $f(x(t))$는 $t$의 1변수 함수.

$$\frac{df}{dt} = \sum_{i=1}^{d} \frac{\partial f}{\partial x_i} \cdot \frac{dx_i}{dt} = \nabla f \cdot \frac{dx}{dt}$$

**직관**: $t$가 조금 변하면 각 $x_i$가 조금씩 변한다. 그 모든 $x_i$의 변화가 합쳐져 $f$를 변하게 한다. 각 경로의 영향을 모두 더한 것.

### 4.5 예시

$f(x_1, x_2) = x_1^2 + x_2^2$. $x_1(t) = t$, $x_2(t) = t^2$.

직접 계산: $f(t, t^2) = t^2 + t^4$. $\frac{df}{dt} = 2t + 4t^3$.

Chain rule로: $\nabla f = (2x_1, 2x_2) = (2t, 2t^2)$. $\frac{dx}{dt} = (1, 2t)$.

$\frac{df}{dt} = 2t \cdot 1 + 2t^2 \cdot 2t = 2t + 4t^3$. 같다. ∎

### 4.6 가장 일반적인 chain rule (벡터 → 벡터 → 스칼라)

$f: \mathbb{R}^m \to \mathbb{R}$, $g: \mathbb{R}^d \to \mathbb{R}^m$. 합성 $f(g(x))$를 $x_i$로 편미분:

$$\frac{\partial}{\partial x_i} f(g(x)) = \sum_{j=1}^{m} \frac{\partial f}{\partial g_j} \cdot \frac{\partial g_j}{\partial x_i}$$

또는 행렬 형태:

$$\nabla_x f(g(x)) = \left(\frac{\partial g}{\partial x}\right)^\top \nabla_g f$$

여기서 $\partial g / \partial x$는 **Jacobian matrix** ($m \times d$ 크기, $j$번째 행이 $\nabla_x g_j$).

이것이 **신경망 backpropagation**의 본질이다 — 각 층의 Jacobian을 거꾸로 곱해 나가며 gradient를 전파.

### 4.7 신경망 예시 (간단)

2층 신경망: $z = W_1 x + b_1$, $h = \sigma(z)$, $y = W_2 h + b_2$, $\mathcal{L} = (y - y^*)^2$.

$\partial \mathcal{L} / \partial W_1$을 구하려면 chain rule을 거꾸로 적용:

$$\frac{\partial \mathcal{L}}{\partial W_1} = \frac{\partial \mathcal{L}}{\partial y} \cdot \frac{\partial y}{\partial h} \cdot \frac{\partial h}{\partial z} \cdot \frac{\partial z}{\partial W_1}$$

각 항이 단순한 미분. 이 곱을 계산하는 알고리즘이 **backpropagation**.

### 4.8 함정

**함정 1**: 인덱스 헷갈림. 어느 변수에 대해 미분하는지 항상 명시.

**함정 2**: 행렬 차원. Jacobian의 모양을 항상 점검 — "($m$차원 → $d$차원)에 작용해야 하니까 $d \times m$ 또는 $m \times d$".

**함정 3**: 합성을 빼먹기. $f(g(h(x)))$면 항이 3개.

### 4.9 다음 장과의 연결

지금까지 결정적인 (deterministic) 세계의 미분만 다뤘다. RL은 본질적으로 **확률적**이다 — 정책이 행동을 확률적으로 뽑고, 환경이 확률적으로 다음 상태를 결정. 그래서 다음 장은 **확률, 적분, 기댓값**.

---

## 5장. 적분, 확률, 기댓값

### 5.1 동기

RL의 목적함수 $J(\pi) = \mathbb{E}_\tau[R(\tau)]$ 자체가 기댓값이다. 이산 분포의 기댓값은 고등학교 수준이지만, 연속 분포의 기댓값은 **적분**으로 표현된다. 적분의 의미를 다시 짚고 기댓값을 단단히 잡자.

### 5.2 정적분의 직관 (Riemann Sum)

함수 $f: [a, b] \to \mathbb{R}$의 정적분:

$$\int_a^b f(x)\, dx$$

기하적 의미: $x$축, $x = a$, $x = b$, 그래프 $y = f(x)$로 둘러싸인 영역의 **면적** (부호 있음 — $f < 0$이면 음).

엄밀한 정의 (Riemann sum):

$$\int_a^b f(x)\, dx := \lim_{n \to \infty} \sum_{i=1}^{n} f(x_i^*) \cdot \Delta x_i$$

여기서 $[a, b]$를 $n$개 구간으로 나누고 $\Delta x_i$는 $i$번째 구간의 너비, $x_i^*$는 그 구간 안의 임의의 점.

**직관**: 면적을 가로 너비 $\Delta x$, 세로 높이 $f(x_i^*)$인 직사각형들로 잘게 쪼개 합한다. 잘게 쪼갤수록 면적의 진짜 값에 가까워진다.

### 5.3 미적분의 기본정리 (복습)

$F(x)$가 $f(x)$의 부정적분 ($F'(x) = f(x)$)이면:

$$\int_a^b f(x)\, dx = F(b) - F(a)$$

(고등학교 마지막에 배우는 그것.) 이게 적분 계산의 실용적 도구.

### 5.4 확률 — 다시 정리

**확률공간**은 (단순화하면) 다음 세 요소.

1. **표본공간 (sample space)** $\Omega$: 가능한 모든 결과.
2. **사건 (event)**: $\Omega$의 부분집합.
3. **확률 (probability)** $\mathbb{P}$: 사건에 [0, 1] 값을 주는 함수.

이산 vs 연속:

- **이산 (discrete)**: $\Omega$가 유한 또는 셀 수 있음. 확률은 각 결과에 직접 부여 가능.
- **연속 (continuous)**: $\Omega = \mathbb{R}$ 같은. 한 점의 확률은 0이지만, 구간이나 영역에는 확률이 있음.

### 5.5 확률밀도 함수 (Probability Density Function, PDF)

연속 확률변수 $X$의 분포를 표현하는 함수 $p: \mathbb{R} \to \mathbb{R}_{\geq 0}$.

성질:

1. $p(x) \geq 0$ for all $x$.
2. $\int_{-\infty}^{\infty} p(x)\, dx = 1$ (전체 확률은 1).

확률 계산:

$$\mathbb{P}(a \leq X \leq b) = \int_a^b p(x)\, dx$$

**핵심 함정**: $p(x)$ 자체는 확률이 아니다 — 한 점에서의 "확률 밀도"일 뿐. 확률은 적분 (구간의 면적)으로만 얻어진다. $p(x)$가 1보다 클 수도 있다 (밀도이므로).

### 5.6 기댓값 (Expectation) — 정의

**이산 분포**: $X$가 값 $x_1, x_2, \dots$를 확률 $p_1, p_2, \dots$로 가질 때:

$$\mathbb{E}[X] := \sum_i x_i \cdot p_i$$

예: 주사위 1회 던지기. $X \in \{1,2,3,4,5,6\}$, 각 $p_i = 1/6$. $\mathbb{E}[X] = (1+2+3+4+5+6)/6 = 3.5$.

**연속 분포**: $X$가 PDF $p(x)$를 가질 때:

$$\mathbb{E}[X] := \int_{-\infty}^{\infty} x \cdot p(x)\, dx$$

이산의 합이 연속에서 적분으로 자연스럽게 옮겨감.

**일반화 (함수의 기댓값)**:

$$\mathbb{E}[f(X)] = \sum_i f(x_i) p_i \quad \text{또는} \quad \int f(x) p(x)\, dx$$

### 5.7 기댓값의 선형성 — 항상 성립

$$\mathbb{E}[aX + bY] = a\, \mathbb{E}[X] + b\, \mathbb{E}[Y]$$

**$X, Y$가 독립일 필요 없다.** 이게 강력한 도구 — 복잡한 기댓값을 단순 항의 합으로 풀 수 있다.

증명 (이산, 결합분포 $p(x, y)$):

$$\mathbb{E}[aX + bY] = \sum_{x,y} (ax + by) p(x,y) = a \sum_{x,y} x\, p(x,y) + b \sum_{x,y} y\, p(x,y)$$

$\sum_y p(x,y) = p_X(x)$ (주변분포)이므로:

$$= a \sum_x x\, p_X(x) + b \sum_y y\, p_Y(y) = a\, \mathbb{E}[X] + b\, \mathbb{E}[Y] \quad \blacksquare$$

### 5.8 조건부 기댓값 (Conditional Expectation)

$Y = y$가 주어졌을 때 $X$의 기댓값:

$$\mathbb{E}[X | Y = y] = \sum_x x \cdot p(x | y) \quad \text{또는} \quad \int x \cdot p(x|y)\, dx$$

여기서 $p(x|y) = p(x, y) / p_Y(y)$ (조건부 확률).

이 결과는 $y$의 함수이므로 $\mathbb{E}[X|Y]$로 표기하면 그건 **확률변수**다 (Y에 대한 함수).

### 5.9 Tower Property (반복 기댓값 정리)

$$\mathbb{E}[X] = \mathbb{E}_Y[\mathbb{E}_X[X | Y]]$$

**직관**: "전체 평균은 부분 평균들의 평균이다."

증명 (이산):

$$\mathbb{E}_Y[\mathbb{E}_X[X|Y]] = \sum_y p_Y(y) \cdot \mathbb{E}[X|Y=y] = \sum_y p_Y(y) \sum_x x\, p(x|y)$$

$p_Y(y) p(x|y) = p(x, y)$이므로:

$$= \sum_y \sum_x x\, p(x, y) = \sum_x x \sum_y p(x,y) = \sum_x x \cdot p_X(x) = \mathbb{E}[X] \quad \blacksquare$$

이 trick이 RL의 Bellman 방정식 유도에서 핵심.

### 5.10 예시 — Trajectory의 기댓값

$\mathbb{E}_\tau[R(\tau)]$는 보기엔 복잡하지만, 정의는:

- 이산 trajectory 공간이면 $\sum_\tau p(\tau) R(\tau)$.
- 연속이면 $\int p(\tau) R(\tau)\, d\tau$.

선형성 덕분에 다음이 성립:

$$\mathbb{E}\!\left[\sum_t \gamma^t r_t\right] = \sum_t \gamma^t\, \mathbb{E}[r_t]$$

(독립이 아니어도.) 이게 RL 목적함수 분해의 토대.

### 5.11 함정

- **함정 1**: PDF $p(x)$를 확률로 착각. 확률은 적분 결과.
- **함정 2**: 선형성을 잊어버림. "$X, Y$가 독립이어야 합쳐진다"는 오해.
- **함정 3**: 기댓값은 분포의 한 측면일 뿐. 분산 (variance), 분포 모양도 따로 봐야 할 때 있음.

### 5.12 다음 장과의 연결

기댓값을 풀었다. 다음은 RL 목적함수의 **gradient**를 어떻게 구할까. 분포 자체가 파라미터에 의존하기에 단순 미분이 안 된다. 해결책이 **log-derivative trick**. 그 전에 자연로그 $e$의 깊이를 다시 짚자.

---

## 6장. 지수, 로그, 그리고 Log-Derivative Trick

### 6.1 동기

자연로그 $\log = \log_e$는 RL의 거의 모든 식에 등장한다. KL divergence, log-likelihood, log-derivative trick, entropy, ... 왜 자연로그가 특별한지, 그리고 log-derivative trick이 어떻게 RL 전체를 떠받치는지 이 장에서 정리.

### 6.2 자연상수 $e$

$$e := \lim_{n \to \infty} \left(1 + \frac{1}{n}\right)^n = 2.71828\ldots$$

또는:

$$e := \sum_{n=0}^{\infty} \frac{1}{n!} = 1 + 1 + \frac{1}{2} + \frac{1}{6} + \frac{1}{24} + \cdots$$

**왜 특별한가**: $f(x) = e^x$는 자기 자신이 도함수. 즉 $\frac{d}{dx} e^x = e^x$. 이 성질 때문에 미적분이 가장 깔끔.

### 6.3 자연로그

$\log x = \log_e x$는 $e^x$의 역함수.

성질 (고등학교 복습):

$$\log(xy) = \log x + \log y$$

$$\log(x/y) = \log x - \log y$$

$$\log(x^n) = n \log x$$

$$e^{\log x} = x, \quad \log(e^x) = x$$

### 6.4 자연로그의 도함수

$$\frac{d}{dx} \log x = \frac{1}{x}$$

**유도**: $y = \log x \Leftrightarrow x = e^y$. 양변을 $x$로 미분 (좌변 chain rule):

$$1 = e^y \cdot \frac{dy}{dx} = x \cdot \frac{dy}{dx}$$

$$\Rightarrow \frac{dy}{dx} = \frac{1}{x} \quad \blacksquare$$

이 한 줄이 다음 모든 것의 토대.

### 6.5 Log-Derivative Trick — 정의와 유도

미분 가능한 분포 $p_\theta(x)$ (즉 $\theta$에 의존하는 PDF)에 대해:

$$\boxed{\nabla_\theta p_\theta(x) = p_\theta(x) \cdot \nabla_\theta \log p_\theta(x)}$$

**유도** — 단 두 줄:

$$\nabla_\theta \log p_\theta(x) = \frac{1}{p_\theta(x)} \cdot \nabla_\theta p_\theta(x)$$

(chain rule + $\log$의 미분이 $1/x$.)

양변에 $p_\theta(x)$ 곱:

$$p_\theta(x) \cdot \nabla_\theta \log p_\theta(x) = \nabla_\theta p_\theta(x) \quad \blacksquare$$

이렇게 평범해 보이는 항등식이 RL 전체를 떠받친다.

### 6.6 왜 이게 RL에서 결정적인가

RL의 목적함수: $J(\theta) = \mathbb{E}_{x \sim p_\theta}[f(x)]$.

여기서 분포 자체가 $\theta$에 의존. Gradient는?

$$\nabla_\theta J(\theta) = \nabla_\theta \int p_\theta(x) f(x)\, dx = \int \nabla_\theta p_\theta(x) \cdot f(x)\, dx$$

(미분과 적분의 순서 교환 — Leibniz rule 가정.)

여기서 log-derivative trick 적용:

$$= \int p_\theta(x) \nabla_\theta \log p_\theta(x) \cdot f(x)\, dx = \mathbb{E}_{x \sim p_\theta}[f(x) \nabla_\theta \log p_\theta(x)]$$

**핵심 결과**: gradient를 다시 **기댓값** 형태로 표현. 이건 Monte Carlo로 추정 가능 ($x_i \sim p_\theta$를 뽑아 평균).

이 한 줄이 REINFORCE, PPO, GRPO 모두의 출발점.

### 6.7 직관 — log-derivative trick이 말하는 것

$\nabla_\theta \log p_\theta(x)$는 "**$\theta$가 $x$의 확률을 어느 방향으로 어떻게 바꾸는가**"의 척도. 보상이 클수록 그 $x$의 log-확률을 더 강하게 올리는 방향으로 $\theta$를 업데이트 — 이게 policy gradient의 직관.

### 6.8 예시 — Bernoulli

$X \in \{0, 1\}$가 Bernoulli 분포: $p_\theta(X = 1) = \theta$, $p_\theta(X = 0) = 1 - \theta$.

$x = 1$인 경우: $\log p_\theta(1) = \log \theta$. $\nabla_\theta \log p_\theta(1) = 1/\theta$.

$x = 0$인 경우: $\log p_\theta(0) = \log(1-\theta)$. $\nabla_\theta \log p_\theta(0) = -1/(1-\theta)$.

직관: $x=1$ 결과가 자주 나왔다면 $1/\theta$ 방향 (양) → $\theta$를 키우는 방향. $x=0$이 자주 나왔다면 $-1/(1-\theta)$ 방향 (음) → $\theta$를 줄이는 방향. 자연스럽다.

### 6.9 다음 장과의 연결

Gradient를 (확률적으로) 추정할 수 있게 되었다. 추정한 gradient를 **어떻게 사용해서 손실을 줄이는가**? — Gradient descent.

---

## 7장. Gradient Descent

### 7.1 동기

함수 $\mathcal{L}: \mathbb{R}^d \to \mathbb{R}$를 최소화하고 싶다 (예: 신경망 손실). 직접 풀기는 어렵다 ($d$가 크고 비볼록). 대신 **반복적**으로 해를 갱신하는 방법: gradient descent.

### 7.2 1차원 직관

1변수 $f: \mathbb{R} \to \mathbb{R}$를 최소화한다고 하자.

- 현재 위치 $x_k$에서 $f'(x_k) > 0$이면 함수가 증가 → 왼쪽 (음의 방향)으로 가야 감소.
- $f'(x_k) < 0$이면 오른쪽 (양의 방향)으로.

요약: **$-f'$ 방향**으로 가면 항상 감소. 보폭(step size) $\eta > 0$을 정하면 갱신 규칙:

$$x_{k+1} = x_k - \eta \cdot f'(x_k)$$

### 7.3 다변수로 확장

$\mathcal{L}: \mathbb{R}^d \to \mathbb{R}$에 대해 1차원 직관을 그대로:

$$\boxed{\theta_{k+1} = \theta_k - \eta \cdot \nabla \mathcal{L}(\theta_k)}$$

이게 **gradient descent**.

§3.6에서 보았듯 $-\nabla \mathcal{L}$은 가장 빠른 감소 방향. 그쪽으로 $\eta$만큼 이동.

### 7.4 학습률 (Learning Rate) $\eta$의 역할

$\eta$가:

- **너무 작으면**: 매 step의 진척이 작아 학습이 느림.
- **너무 크면**: 최솟값을 지나쳐 (overshoot) 발산하거나 진동.
- **적절하면**: 빠르게 수렴.

실제로 $\eta$ 튜닝은 RL/딥러닝에서 매우 민감.

### 7.5 예시 — 손계산

$f(x) = x^2$를 minimum ($x = 0$)을 향해 gradient descent.

- $f'(x) = 2x$. 갱신: $x_{k+1} = x_k - \eta \cdot 2 x_k = (1 - 2\eta) x_k$.
- $\eta = 0.1$: $x_{k+1} = 0.8\, x_k$. 시작 $x_0 = 1$이면 $x_1 = 0.8$, $x_2 = 0.64$, ... → 0으로 수렴.
- $\eta = 0.5$: $x_{k+1} = 0$. 한 step에 정답 (운 좋은 경우).
- $\eta = 1$: $x_{k+1} = -x_k$. 진동.
- $\eta = 1.5$: $x_{k+1} = -2 x_k$. 발산.

### 7.6 Gradient Ascent

최대화 문제는 부호만 반대:

$$\theta_{k+1} = \theta_k + \eta \cdot \nabla J(\theta_k)$$

RL에서 목적함수 $J$를 최대화할 때 이 형태.

### 7.7 Stochastic Gradient Descent (SGD)

실제 RL/딥러닝의 표준. Gradient를 정확히 계산하는 대신 **확률적 추정**으로 대체.

$$\theta_{k+1} = \theta_k - \eta \cdot \hat{g}_k$$

여기서 $\hat{g}_k$는 미니배치 또는 trajectory 샘플에서 계산한 gradient의 unbiased 추정.

이 추정에 noise가 있더라도, **평균적으로** 옳은 방향이라면 수렴 (조건: $\eta_k$의 적절한 감소 등).

### 7.8 변형: Adam

Adam (Kingma & Ba 2015): 1차 모멘트 (평균)와 2차 모멘트 (분산)를 함께 추정해 학습률을 적응적으로 조절. 딥러닝의 표준 옵티마이저.

대략:

$$m_k = \beta_1 m_{k-1} + (1-\beta_1) \hat{g}_k$$
$$v_k = \beta_2 v_{k-1} + (1-\beta_2) \hat{g}_k^2$$
$$\theta_{k+1} = \theta_k - \eta \cdot \frac{m_k}{\sqrt{v_k} + \epsilon}$$

(보정항 등 디테일은 생략.) RL의 최적화에서 Adam이 흔히 쓰임.

### 7.9 함정

- **Local minimum**: gradient descent는 local min에 갇힐 수 있다 (비볼록 함수). 신경망에서는 흔하지만, 실제로 큰 문제로 드러나는 경우는 의외로 적다 (saddle point가 더 큰 문제).
- **Vanishing/exploding gradients**: 깊은 신경망에서 gradient가 사라지거나 폭발 — 정규화, 초기화, residual connection 등으로 완화.
- **학습률 스케줄**: 후반에 $\eta$를 줄이면 안정성 ↑.

### 7.10 다음 장과의 연결

Gradient descent로 손실을 최소화하는 도구를 얻었다. RL에서는 gradient를 추정해야 하는데, 그 추정에 자주 쓰는 두 도구가 **importance sampling**과 **KL divergence**다 (PPO, GRPO의 핵심). 다음 장에서.

---

## 8장. Importance Sampling과 KL Divergence

### 8.1 Importance Sampling — 동기

$\mathbb{E}_{x \sim p}[f(x)]$를 추정하고 싶은데, $p$에서 직접 샘플을 못 뽑거나 비싼 경우. 대신 **다른 분포 $q$의 샘플**을 빌려 쓰고 싶다.

### 8.2 정의와 유도

$$\mathbb{E}_{x \sim p}[f(x)] = \int p(x) f(x)\, dx = \int q(x) \cdot \frac{p(x)}{q(x)} f(x)\, dx = \mathbb{E}_{x \sim q}\!\left[\frac{p(x)}{q(x)} f(x)\right]$$

**Importance ratio (비율)**: $w(x) = p(x)/q(x)$.

조건: $p(x) > 0$인 곳에서 $q(x) > 0$ (즉 $q$가 $p$의 support를 cover). 그렇지 않으면 위 등식이 깨지거나 $w$가 정의 안 됨.

### 8.3 직관

$q$에서 샘플을 뽑되, $p$에서 나왔다면 더 자주/덜 자주 나타날 양에 비례해 가중치 $w(x)$를 곱한다. 평균적으로 $p$에서 뽑은 효과를 흉내.

### 8.4 예시 — 편향된 동전

공정한 동전 ($p$): 앞면 $p_H = 0.5$, 뒷면 $p_T = 0.5$.
편향된 동전 ($q$): 앞면 $q_H = 0.8$, 뒷면 $q_T = 0.2$.

$f(앞) = 1$, $f(뒤) = 0$이라 하자. $\mathbb{E}_p[f] = 0.5$ (당연).

편향 동전을 쓰면:

$$\mathbb{E}_q\!\left[\frac{p}{q} f\right] = q_H \cdot \frac{p_H}{q_H} \cdot 1 + q_T \cdot \frac{p_T}{q_T} \cdot 0 = p_H = 0.5$$

같은 답을 얻음.

### 8.5 분산의 함정

Importance sampling은 **unbiased**지만 분산은 $q$에 따라 매우 클 수 있다. $w(x) = p(x)/q(x)$가 큰 곳에서 $q$의 샘플이 드물면 추정 분산 폭발.

**경험칙**: $q$가 $p$와 너무 다르면 importance sampling이 망가진다. PPO의 clipping이 바로 이걸 막는 장치.

### 8.6 KL Divergence — 동기

두 분포 $p, q$가 얼마나 다른가? 다양한 측도가 있지만, RL에서 가장 흔한 것이 **KL divergence**.

### 8.7 정의

$$D_{\mathrm{KL}}(p \,\|\, q) := \mathbb{E}_{x \sim p}\!\left[\log \frac{p(x)}{q(x)}\right] = \int p(x) \log \frac{p(x)}{q(x)}\, dx$$

(또는 이산 분포면 $\sum_x$.)

### 8.8 핵심 성질

**(1) 비음수 (non-negativity)**:

$$D_{\mathrm{KL}}(p \,\|\, q) \geq 0$$

등호는 $p = q$일 때만.

**(2) 비대칭**:

$$D_{\mathrm{KL}}(p \,\|\, q) \neq D_{\mathrm{KL}}(q \,\|\, p) \quad \text{(일반적)}$$

**(3) 거리 함수가 아님**: 삼각 부등식 안 됨.

### 8.9 비음수 증명 (Gibbs' Inequality)

도구: **Jensen's inequality**. $\log$가 concave 함수이므로:

$$\mathbb{E}[\log X] \leq \log \mathbb{E}[X]$$

증명:

$$D_{\mathrm{KL}}(p \,\|\, q) = \mathbb{E}_p\!\left[\log \frac{p(x)}{q(x)}\right] = -\mathbb{E}_p\!\left[\log \frac{q(x)}{p(x)}\right]$$

Jensen (concave $\log$, $\Rightarrow$ $\mathbb{E}[\log X] \leq \log \mathbb{E}[X]$):

$$\mathbb{E}_p\!\left[\log \frac{q(x)}{p(x)}\right] \leq \log \mathbb{E}_p\!\left[\frac{q(x)}{p(x)}\right] = \log \int p(x) \cdot \frac{q(x)}{p(x)}\, dx = \log \int q(x)\, dx = \log 1 = 0$$

따라서 $-\mathbb{E}_p[\cdot] \geq 0$. ∎

등호는 Jensen이 등호일 때 — $\log$가 strictly concave이므로 $q/p$가 상수일 때만, 그리고 적분이 1이 되려면 그 상수가 1, 즉 $q = p$.

### 8.10 직관 — 코딩 길이로 해석

정보이론 시각: $-\log q(x)$는 분포 $q$를 가정해 $x$를 인코딩할 때의 비트 수. $\mathbb{E}_p[-\log q] = $ "$p$에서 뽑은 데이터를 $q$로 인코딩할 때 평균 비트 수".

$D_{\mathrm{KL}}(p \| q) = \mathbb{E}_p[-\log q] - \mathbb{E}_p[-\log p] = $ "$q$를 잘못된 모델로 썼을 때의 추가 비트 수".

따라서 KL은 "$p$를 $q$로 근사할 때 잃는 정보량".

### 8.11 RL에서의 KL — 두 가지 사용

**(1) Trust Region (PPO/TRPO)**:

$D_{\mathrm{KL}}(\pi_{\text{old}} \,\|\, \pi_\theta) \leq \delta$ 같은 제약. "정책이 너무 변하지 않게."

**(2) RLHF/GRPO 정규화**:

목적함수에 $- \beta\, D_{\mathrm{KL}}(\pi_\theta \,\|\, \pi_{\text{ref}})$ 항. "기준 정책에서 너무 멀어지지 않게."

비대칭성 때문에 어느 쪽이 안에 들어가는지가 중요. RLHF는 보통 $\pi_\theta$를 첫 인자, $\pi_{\text{ref}}$를 둘째.

### 8.12 예시 — 두 정규분포의 KL

$p = \mathcal{N}(\mu_1, \sigma^2)$, $q = \mathcal{N}(\mu_2, \sigma^2)$ (같은 분산).

계산 (디테일 생략):

$$D_{\mathrm{KL}}(p \,\|\, q) = \frac{(\mu_1 - \mu_2)^2}{2 \sigma^2}$$

평균이 가까울수록 KL이 작다. 분산이 클수록 같은 평균 차이가 덜 두드러진다.

### 8.13 다음 장과의 연결

이 책자의 도구는 다 갖췄다. 본 책자의 모든 도구가 `rl-foundations-textbook.md`의 본문 (1~6장)에서 어떻게 쓰이는지 다시 보면, 모든 식이 친숙해질 것이다.

특히:

- **Policy Gradient Theorem**: log-derivative trick (6장) + 기댓값의 적분 (5장) + chain rule (4장).
- **Bellman 방정식**: tower property (5장).
- **PPO clipped objective**: importance sampling (8장) + chain rule (4장).
- **GRPO**: 그룹 평균이 $V^\pi(s)$의 Monte Carlo 추정 (5장).

본 책자 → `rl-foundations-textbook.md` → `grpo-intuition.md`의 순서로 다시 한 번 훑어보기를 권한다.

---

## 부록 A. 자주 나오는 기호 사전

| 기호 | 의미 | 어디서 |
|------|------|--------|
| $f', \frac{df}{dx}$ | 1변수 도함수 | 1장 |
| $\partial f / \partial x_i$ | 편미분 | 3장 |
| $\nabla f$ | gradient (편미분의 벡터) | 3장 |
| $\mathbb{E}[X]$ | 기댓값 | 5장 |
| $\mathbb{E}_{x \sim p}[f(x)]$ | 분포 $p$ 하의 $f$ 기댓값 | 5장 |
| $p(x), q(x)$ | 확률밀도 함수 (PDF) | 5장 |
| $\int f(x)\, dx$ | 적분 | 5장 |
| $\log$ | 자연로그 (밑 $e$) | 6장 |
| $\nabla_\theta \log p_\theta(x)$ | log-derivative | 6장 |
| $\eta$ | 학습률 (learning rate) | 7장 |
| $w(x) = p(x)/q(x)$ | importance ratio | 8장 |
| $D_{\mathrm{KL}}(p \| q)$ | KL divergence | 8장 |
| $\langle x, y \rangle$ | 내적 | 2장 |
| $\|x\|$ | 노름 | 2장 |

## 부록 B. 자주 헷갈리는 점

### B.1 PDF는 확률이 아니다

연속 분포 $p(x)$는 1보다 클 수도 있다. 한 점의 확률은 0; 구간의 확률만 정의된다 (적분).

### B.2 기댓값의 선형성은 항상 성립

독립 여부와 무관. 분산의 합 $\mathrm{Var}(X+Y) = \mathrm{Var}(X) + \mathrm{Var}(Y)$는 독립일 때만 성립 (다름).

### B.3 KL은 거리가 아니다

비대칭. 삼각 부등식 안 됨. "거리 같은 측도"이지만 metric의 수학적 정의를 만족하지 않음.

### B.4 Gradient는 벡터, 편미분은 스칼라

$\nabla f(x) \in \mathbb{R}^d$, $\partial f / \partial x_i \in \mathbb{R}$.

### B.5 Importance sampling의 위험

$q$가 $p$와 너무 다르면 분산 폭발. 안전 사용 조건: $w(x)$가 bounded (PPO의 clipping이 바로 이걸 강제).

### B.6 Log의 밑

본 책자의 $\log$는 자연로그. ML 논문에서도 보통 자연로그. 정보이론 일부 문헌에서는 $\log_2$ — 단위가 비트. 맥락 확인.

### B.7 Chain rule의 인덱스

다변수 chain rule에서 인덱스를 빼먹기 쉽다. 항상 "어느 변수에 대해 미분하는지", "합산되는 인덱스가 무엇인지" 명시.

### B.8 Gradient descent가 항상 수렴하지는 않는다

학습률이 크면 발산. 비볼록 함수에서는 local minimum 또는 saddle에 갇힐 수 있다. 그래도 실용적으로는 잘 작동 — 신경망 학습의 미스터리 중 하나.

---

## 끝맺음

이 책자는 "고등학교 수학에서 RL 기초로 가는 다리"를 8장으로 놓았다. 다리 위에 섰다면, 이제 본 책자의 출발점이었던 `rl-foundations-textbook.md`로 돌아가서 읽어보자. 같은 식이지만 이번엔 모든 기호가 친숙하게 보일 것이다.

**다음 단계 추천**:

1. `rl-foundations-textbook.md` 1-6장 정독 — 본 책자의 도구가 어디서 어떻게 쓰이는지 확인.
2. `grpo-intuition.md` — GRPO를 직관적으로.
3. `m2grpo-paper-deep-dive.md` — swarm 응용에 가장 가까운 사례.

**막혔을 때**: 본 책자의 해당 장으로 돌아오기. 막힌 한 줄을 손으로 다시 풀어보면 거의 항상 풀린다.

수학은 도구다. 도구를 다듬어 본인의 문제 (swarm formation/control)를 해결하시기를.
