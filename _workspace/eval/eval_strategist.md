# 연구 프레이밍 평가 (Strategist)

> 평가자 역할: research-strategist (연구의 "왜·무엇을" 책임)
> 평가 대상: NRPO — GRPO를 swarm formation control에 적용
> 평가 일자: 2026-06-11
> 근거 자료: CLAUDE.md, nrpo-research-proposal.md, research-proposal.md, grpo-swarm-research-prospect.md, nrpo-laplacian-proof.md, paper-draft.md

---

## 종합 판정

주제(GRPO×swarm formation)의 **선택과 진입 타이밍은 타당하다** — 2026.04 시점 GRPO를 formation control에 직접 적용한 검증 논문이 사실상 없고, baseline(MAPPO, M²GRPO)·benchmark(V-formation)가 명확해 publishability 자체는 성립한다. 그러나 현재 프레이밍에는 **세 가지 구조적 약점**이 있다. (1) novelty의 핵심으로 내세운 "Laplacian 동치"가 한 줄 대수 항등식에 불과해 이론적 앵커로는 과대 포장되어 있다. (2) 핵심 가설 H1("이웃 baseline이 self-baseline보다 sample efficient")이 **데이터에 의해 사실상 반증**되었는데(N=3·동일 step budget 모두 NRPO 열위), 논문은 이를 정면 인정하지 않고 "best eval vs final eval"이라는 비대칭 비교로 우위를 주장한다 — 이는 reviewer가 즉시 잡아낼 치명적 프레이밍 결함이다. (3) 실제로 입증된 contribution(Signal Degradation 발견 + analytical KL 처방)이 원래 가설(H1~H3)과 어긋나 있어, "무엇이 이 논문의 한 문장 기여인가"가 흔들린다.

종합하면 — **주제는 살아있으나, contribution을 H1(우위 주장)에서 "Signal Degradation의 발견·분석·완화"로 재정렬해야** 게재 가능한 논문이 된다.

**5점 척도 (프레이밍 타당성·가치): 2.5 / 5**
- 주제 선택·타이밍: 3.5 / 5
- RQ 명확성: 3.0 / 5 (답할 수 있으나 문서 간 정의 불일치)
- 가설 타당성·가치: 2.0 / 5 (반증 가능하나 핵심 가설이 데이터로 기각됨, 처방을 인정 안 함)
- 이론 기여 견고성: 2.0 / 5 (동치는 참이나 사소함, 임팩트 과장)
- 기여 임팩트: 2.5 / 5 (현재 프레이밍은 incremental, 재정렬 시 moderate)

---

## 1. 주제 적절성

**[강점]**
- **갭이 근거에 앵커링되어 있다.** grpo-swarm-research-prospect.md가 "2026.04 기준 GRPO×formation 직접 적용 검증 0건, M²GRPO조차 underwater pursuit(formation 아님)"라고 선행 조사로 갭을 명시 — 방법론(SKILL.md §B)이 요구하는 "주장이 아닌 증거" 기준을 충족한다.
- **약한 angle을 의도적으로 배제했다.** 같은 문서가 "단순 적용(Angle 4)은 incremental reject"라고 자기 진단하고, group 재정의(Angle 1/(c))를 선택했다 — scope 통제가 작동한 흔적.
- **기여 한 문장이 도출은 된다**: "group을 step-level spatial neighbor로 재정의하여 M²GRPO의 두 한계(self-baseline, episode-level credit)를 동시에 푼다." 형식상 SKILL.md의 기여 문장 템플릿을 만족.

**[약점]**
- **기여 한 문장이 데이터와 불일치한다 (가장 심각).** 위 한 문장의 핵심 동사는 "푼다(solve)"인데, 실제 결과는 N=3에서 NRPO가 두 baseline에 모두 패했고(54.1% < M²GRPO 69.6% < MAPPO 74.7%, paper-draft §5.2), 우위는 오직 N=5+KL에서 *비대칭 비교*로만 성립한다. 즉 "해결했다"는 주장의 근거가 약하다. 기여 문장은 익었으나 **결과가 그 문장을 지지하지 못한다** — SKILL.md가 경고한 "덜 익은 주제"의 반대 형태, 즉 "문장이 데이터를 앞질러 간" 경우다.
- **scope는 1편 분량으로 적정하나, 실제 실행은 scope를 못 채웠다.** 계획은 N=3,5,7 × 3알고리즘 × OOD × 4 ablation이지만, 실제 데이터는 N=3·5만, OOD·H2·H3 미실행(CLAUDE.md "다음 할 일"). 논문 1편 분량 자체는 맞으나 **현재 보유 증거로는 main claim 1개를 못 세운다**.

**[개선 제안]**
- 기여 문장을 **결과가 지지하는 형태**로 교체하라: "우리는 step-level neighbor-relative advantage가 **Signal Degradation이라는 고유 실패 모드**를 일으킴을 발견·수식화하고, analytical Gaussian KL로 이를 완화하여 N=5에서 episode-level GRPO를 능가함을 보인다." — 이 문장은 데이터(72.2% best, KL ablation 0.01→0.1 전이)가 실제로 지지한다.
- "동시에 푼다"식 이중 주장(self-baseline + episode-level 동시 해결)을 버리고 **단일 축(step-level credit의 안정화)**으로 좁혀라.

---

## 2. RQ 타당성

**[강점]**
- **RQ가 실험 가능한 형태로 좁혀져 있다.** grpo-swarm-prospect §E의 (c) NRPO 항목은 "명제 명확성 ★★★★★"로 자가 평가하며 H1~H3을 수치 검증 가능한 형태로 명세 — 답할 수 있는 RQ다.
- baseline이 약한 휴리스틱이 아니라 강한 RL(MAPPO centralized critic) + 직접 경쟁자(M²GRPO)로 설정됨 — SKILL.md §C 도메인 팁("강한 RL/SOTA baseline") 충족.

**[약점]**
- **문서 간 RQ/가설 정의가 표류한다 (재현성·신뢰성 문제).** H1~H3이 세 문서에서 서로 다르게 정의된다:
  - nrpo-research-proposal.md §6: H1=sample efficiency, H2=step vs episode(T sweep), H3=Fiedler value 상관.
  - grpo-swarm-prospect §E(c): H1=formation alignment 오차, H2=N-scalability(N=4→8 OOD), H3=multi-reward stability.
  - research-proposal.md §6: H1=sample efficient, H2=step vs episode, H3=Fiedler.
  
  같은 ID(H1/H2/H3)가 다른 명제를 가리킨다. 이는 RQ가 아직 **고정되지 않았다는 신호**이며, experiment-architect가 1:1 매핑할 수 없게 만든다(SKILL.md §C가 가설 ID 부여를 요구하는 이유가 바로 이것).
- **RQ가 "왜(이해 갭)"보다 "더 잘(성능 갭)"에 치우쳐 있다.** SKILL.md §B의 갭 유형 중 (a)성능 갭으로 프레이밍했는데, 정작 실험이 강한 곳은 (c)이해 갭(Signal Degradation 메커니즘)이다. RQ 유형과 실제 강점이 어긋난다.

**[개선 제안]**
- RQ를 **3개로 동결**하고 문서 전체에서 동일 ID로 통일하라. 권장:
  - RQ1(이해): step-level neighbor-relative advantage는 어떤 조건에서 불안정해지는가? → Signal Degradation.
  - RQ2(방법): 그 불안정을 value function 없이 어떻게 완화하는가? → analytical KL.
  - RQ3(조건): neighbor 수(N)·topology가 안정성에 어떻게 영향하는가? → N=3 vs 5(있음), Fiedler(미실행이면 future work로 강등).
- "sample efficiency 우위"는 데이터가 부정하므로 **RQ에서 제거**하고 limitation으로 정직하게 보고.

---

## 3. 가설 타당성·가치 (가설별)

> nrpo-research-proposal.md §6 / research-proposal.md §6 기준으로 평가(가장 자주 인용되는 버전).

### H1 — "이웃(spatial) baseline이 M²GRPO self-baseline보다 sample efficient하다"

**[강점]** 반증 가능한 형태로 적혔다("같은 env steps에서 더 낮은 formation error"). 검증 지표(formation error 감소율)·baseline(M²GRPO)·임계(50%)가 명시됨.

**[약점 — 치명적]**
- **데이터에 의해 사실상 반증됐다.** (a) N=3: NRPO 54.1% < M²GRPO 69.6%(paper-draft §5.2). (b) 동일 50k step: NRPO ~−26%~10% vs M²GRPO 43~45%(§5.4) — sample efficiency는 명백히 NRPO 열위. (c) 유일한 우위(N=5, 72.2% > 67.8%)는 **NRPO=best eval, M²GRPO=final eval**이라는 비대칭 비교(§5.1 "NRPO: best eval; MAPPO/M²GRPO: final eval")다. 같은 기준(final)으로 보면 NRPO 61.6% < M²GRPO 67.8%(§5.4 표) — **즉 공정 비교 시 H1은 기각된다.**
- 이것이 왜 문제인가: 이 비대칭은 reviewer가 표 하나만 봐도 즉시 잡는다. "cherry-picked best eval"은 top-tier에서 desk-reject 사유에 준한다. 가설이 틀린 것보다, **틀린 가설을 비대칭 측정으로 참인 것처럼 프레이밍한 것**이 신뢰성에 더 큰 타격이다.
- "참이라면 가치 있는가?": H1이 참이라면 가치 있다(critic-free가 PPO보다 sample-efficient라는 비직관적 결과). 그러나 현재는 거짓이므로 가치는 음(-).

**[개선 제안]** H1을 "우위 주장"에서 **조건부 명제**로 재정의: "neighbor 수가 충분하고(N≥5) KL 정규화가 있을 때, NRPO의 *최종 수렴 성능*은 M²GRPO와 동등 이상이다." 그리고 반드시 **best/final 기준을 통일**하여 재보고하라. 통일 후에도 우위가 사라지면 H1을 기각으로 정직하게 보고(SKILL.md "실패도 contribution").

### H2 — "Step-level advantage가 episode-level보다 long-horizon(T 큰)에서 유리하다"

**[강점]** 반증 가능하고, NRPO 설계의 두 번째 축(step-level)을 직접 겨냥한 좋은 ablation 가설. T=50/100/200 sweep으로 검증 설계도 명확.

**[약점]** **미실행이다.** CLAUDE.md·paper-draft 어디에도 T sweep 결과 없음(T=100 고정). H2는 NRPO와 M²GRPO를 가르는 가장 본질적 축인데 검증되지 않아, "step-level이 좋다"는 주장 전체가 **공중에 떠 있다**. 더구나 paper-draft가 보여주는 step-level의 실제 효과는 "좋음"이 아니라 "Signal Degradation(불안정)"이다 — H2의 예상 방향과 반대 신호.

**[개선 제안]** H2를 최소 1개라도 실행하라(T=50 vs 200, NRPO vs NRPO-episode ablation). 실행 불가면 H2를 main claim에서 빼고 future work로 명시. "당연한 결과 아닌가?" 검토: step-level이 long-horizon에 유리하다는 건 RL 일반론이라 **자명에 가깝다** — 차별화하려면 "neighbor-relative에서 step-level이 *왜 특별히* 불안정한가"로 각도를 틀어야 가치가 생긴다(이건 이미 Signal Degradation에 있음).

### H3 — "이웃 그래프 Fiedler value(spectral connectivity)와 학습 속도가 양의 상관"

**[강점]** novelty 서사(Laplacian)와 직접 연결되는 가설 — 만약 검증되면 "이론(spectral)↔실험(학습 속도)" 결합으로 임팩트 큼. 반증 가능(상관계수로 정량화).

**[약점]** **미실행이고, 검증 설계가 빈약하다.** topology(full/ring/star)별 학습 속도 측정 계획만 있고 데이터 0건. 또한 N=3,5에서 모두 *full graph*만 썼으므로 topology 변화 축이 비어 있다. "참이라면 가치 있는가?"는 Yes지만, **현재는 가설이 아니라 희망사항**에 가깝다. CLAUDE.md도 H3을 "Option A(N=7) 미실행, 최우선 후보"로만 둠.

**[개선 제안]** H3은 본 논문의 main claim에서 분리하라. N별(3/5/7) 안정성 곡선은 부분적으로 H3의 약한 버전("N↑→std 안정↑→수렴↑")으로 회수 가능하니, **Fiedler 상관 대신 "neighbor 수 N과 안정성"으로 가설을 현실화**하는 것이 실현 가능. 단 이마저 N=3,5 두 점뿐이라 "상관"이라 부르기엔 표본이 부족 — N=7을 반드시 추가하거나 "추세(trend)"로 표현 수위를 낮춰라.

### 가설 전반 메타 평가
- **반증 가능성**: 세 가설 모두 형식상 반증 가능 — 이 점은 좋다.
- **검증 기준 명확성**: H1만 명확(지표·임계 있음). H2·H3은 "예상" 수준.
- **가장 큰 문제**: 검증된 유일한 가설(H1)이 *기각 방향*이고, 살아있는 가치(Signal Degradation)는 **어떤 H에도 없다**. 실제 contribution이 사전 가설 바깥에서 나왔다 — 가설 체계가 연구의 실제 발견을 담지 못하고 있다.

---

## 4. 이론적 기여(Laplacian 동치) 견고성

**[강점]**
- **증명 자체는 정확하다.** $(L_{rw}\mathbf{r})_i = r_i - \frac{1}{d_i}\sum_{k\in\mathcal{N}(i)} r_k = r_i - \mu^{\mathcal{N}(i)}$는 $L_{rw}=I-D^{-1}A$ 정의를 전개하면 곧바로 나오며, 오류 없다. 비정규화 $L$과의 관계(degree scaling)도 정합적.
- **proof 문서가 전제·한계를 정직하게 명시했다 (드문 미덕).** §6에서 "이 동치는 순수 대수적이며, gradient 비편향을 위해 $\mu^{\mathcal{N}(i)}$가 $a^i_t$에 독립이어야 한다"는 핵심 가정을 스스로 적었다. 이는 reviewer가 물을 질문을 선제 방어한다.

**[약점 — novelty의 핵심을 흔드는 지점]**
- **동치가 수학적으로 사소(trivial)하다.** 주장 "$r^i-\mu^{\mathcal{N}(i)} = (L_{rw}\mathbf{r})_i$"는 *$L_{rw}$의 정의를 다시 쓴 것*에 불과하다. "이웃 평균을 뺀다 = random-walk Laplacian을 곱한다"는 동어반복에 가깝다 — 라플라시안의 행 정규화 형태가 곧 "자기값 − 이웃평균"이기 때문. 이를 **Theorem/Proposition으로 격상하고 "algorithmic novelty의 핵심 근거"(research-proposal §4.2, paper-draft contribution 1)라 부르는 것은 과장**이다. top-tier reviewer는 "이건 정리가 아니라 정의의 재서술(notation)"이라 평할 가능성이 높다.
- **consensus 동역학 연결은 객체가 어긋난 유비(analogy)다.** consensus $\dot{x}=-Lx$는 *상태 벡터* $x$를 이웃 평균으로 수렴시킨다. NRPO는 같은 연산자를 *보상 벡터* $\mathbf{r}$에 적용해 *baseline*으로 쓴다. 즉 "수렴시키는 대상"(상태)과 "baseline 계산 대상"(보상)이 다른 객체다. paper-draft §3.2 Corollary가 "NRPO reinforces agent $i$ in proportion to outperforming neighbors = formation consensus를 driving하는 signal"이라 단정하지만, **보상-편차를 advantage로 쓴다고 상태가 consensus로 간다는 보장은 없다** — 그 사이엔 policy gradient 학습이라는 비자명한 매개가 있고, 게다가 §6 한계가 인정하듯 gradient 비편향 가정이 추가로 필요하다. 이 점프를 메우지 않으면 "control theory와 연결"은 수사(rhetoric)에 머문다.
- **결과적으로 이 동치는 motivation은 되지만 contribution은 아니다.** "이웃 평균 baseline을 쓰는 게 consensus와 같은 구조라 자연스럽다"는 *동기 문단*으로는 훌륭하다. 그러나 이를 4대 contribution 중 첫 번째 "principled connection / equivalence proof"로 내세우면, 그 무게를 못 버틴다.

**[개선 제안]**
- 동치를 **Theorem에서 Remark/Motivation으로 강등**하고, "NRPO baseline은 1-hop graph Laplacian filtering으로 해석된다"는 *해석적 연결*로 정직하게 표현하라. "증명한다(prove equivalence)"는 동사를 "해석한다(interpret as)"로 낮춰라.
- consensus 연결을 contribution으로 살리려면 **비자명한 정리**가 필요하다. 예: "NRPO advantage로 policy gradient를 따를 때, 특정 조건에서 formation error의 기댓값이 단조 감소한다"는 convergence 류 명제. 이게 있으면 진짜 이론 기여가 되고, 없으면 유비에 그친다. (현재 문서엔 없음 — "초안에 명시 안 됨".)
- §6의 "행동 독립성 가정"은 **본문 정리의 전제로 끌어올려** 명시하라. 숨기면 reviewer가 치명타로 쓴다.

---

## 5. 기여 임팩트 (incremental vs substantial)

**[강점]**
- **Signal Degradation 발견은 substantial에 근접한 진짜 기여다.** "좋은 정책 → 이웃 보상 std→0 → advantage가 noise → policy drift"는 (a) step-level group-relative 방법 고유의 실패 모드이고, (b) 수식 조건($\sigma^{\mathcal{N}(i)}\to 0$)으로 특징지어지며, (c) 경험적 증거(N=3 best→final 18cm 회귀, N=5 seed1 발산)와 (d) 처방(analytical KL)까지 갖췄다. 이 4박자는 reviewer가 "novel insight"로 인정할 만하다.
- **analytical KL의 미세한 통찰("sample-based KL은 logσ에 대해 기댓값 gradient 0")**도 가치 있다(paper-draft §3.4, A.2). 이것이 사실이라면(검증 필요) 작지만 재사용 가능한 기여 — Gaussian policy + KL을 쓰는 누구에게나 유용.

**[약점]**
- **현재 프레이밍은 incremental로 읽힌다.** 논문이 스스로 내건 main claim("NRPO+KL 72.2% > M²GRPO 67.8% > MAPPO 64.2%")은 (a) 4.4%p 차이로 작고, (b) 3 seeds로 통계 검정 없음(SKILL.md가 요구한 "p<0.05, 5+ seeds" 미충족 — paper-draft에 유의성 검정 없음), (c) best/final 비대칭으로 흔들린다. "기존을 갈아끼워 4%p 좋아졌다"는 전형적 incremental 서사.
- **갭의 수혜자가 모호하다.** SKILL.md §B는 "이 갭을 메우면 누가 무엇을 얻는가"를 요구한다. 현재 "swarm formation 실무자"라기엔 절대 성능이 MAPPO에 sample efficiency로 20배 뒤지고(§6.4), "MARL 이론가"라기엔 동치가 사소하다. 수혜자가 분명한 건 **"step-level group-relative RL을 설계하는 연구자"** — 이들은 Signal Degradation 경고와 KL 처방을 얻는다. 그런데 논문은 이 독자를 1순위로 겨냥하지 않고 "더 좋은 formation 알고리즘"으로 포지셔닝한다.
- **"실패도 contribution" 안전망에 과의존.** 세 문서 모두 worst case에서 "Benchmark paper로 전환"을 둔다. 안전하지만, 이는 strategist 관점에서 "main claim에 확신이 없다"는 신호이기도 하다.

**[개선 제안]**
- **포지셔닝 전환**: "NRPO가 더 좋다"(성능 논문) → "step-level neighbor-relative RL의 실패 모드와 처방"(방법/분석 논문). 후자는 수혜자(GRPO 변종 설계자)가 명확하고, 4%p 우위에 논문 운명을 걸지 않아도 된다. Signal Degradation을 title-level contribution으로 끌어올려라.
- main 비교표에 **통계 검정(5+ seeds, paired test 또는 효과크기)**을 반드시 추가. 3 seeds·4%p로는 substantial 주장 불가.
- venue 기대(ICRA/RA-L)는 현실적이나, **현재 증거로는 workshop/RA-L이 상한**임을 인정하고 그에 맞춰 claim 강도를 조절하라.

---

## 가장 중요한 개선 권고 Top 3

**1. [신뢰성·치명적] best/final 비교 기준을 통일하고, H1의 결과를 정직하게 재프레이밍하라.**
현재 "NRPO best eval(72.2%) > M²GRPO final eval(67.8%)"는 비대칭 비교이며, 같은 기준(final)에선 NRPO(61.6%)가 진다. 이 단일 불일치가 논문 전체 신뢰성을 무너뜨린다(reviewer 즉시 적발). → 모든 알고리즘을 동일 기준으로 재보고하고, 우위가 사라지면 "동등 + 안정성 이점"으로 claim을 낮춰라. + 3 seeds를 5+ seeds로 늘려 통계 검정 추가.

**2. [기여 재정렬] Contribution의 무게중심을 "성능 우위(H1)"에서 "Signal Degradation 발견·분석·KL 처방"으로 옮겨라.**
실제로 데이터가 지지하는 substantial한 기여는 H1이 아니라 Signal Degradation이다. 그런데 이것은 사전 가설(H1~H3) 어디에도 없다. → 가설 체계를 재구성(권고: RQ1=실패 모드 규명, RQ2=KL 완화, RQ3=N/topology 효과)하고, title·abstract·contribution 1번을 Signal Degradation으로 교체하라. 이 재정렬만으로 incremental → moderate 기여로 격상 가능.

**3. [이론 정직성] Laplacian "동치 증명"을 Theorem에서 Motivation/Remark로 강등하고, consensus 연결의 객체 불일치(상태 vs 보상)를 명시하라.**
동치는 참이나 사소(정의의 재서술)하고, consensus 유비는 "상태를 수렴시킴" vs "보상을 baseline으로 씀"이 다른 객체라 비약이 있다. "prove equivalence"를 "interpret as Laplacian filtering"으로 낮추고, 진짜 이론 기여를 원하면 convergence류 명제를 추가하라(없으면 유비임을 인정). + §6의 행동 독립성 가정을 본문 전제로 노출하라.

---

## 부록: 평가의 한계
- 본 평가는 제시된 6개 문서에 한정한다. 실험 raw log·코드는 검토하지 않았으므로, 수치(예: 72.2%, sample-based KL gradient 0 주장)의 *재현성*은 검증 범위 밖이다.
- H2(T sweep)·H3(Fiedler)·OOD 결과는 문서에 데이터가 없어 "미실행"으로 판단했다. 별도 결과가 있다면 본 평가의 해당 부분은 갱신되어야 한다 — 초안에 명시 안 됨.
