# 연구 제안서 v2
# NRPO: Neighbor-Relative Policy Optimization for Swarm Formation Control
### — Signal Degradation in Critic-Free Group-Relative Multi-Agent RL

> **버전**: v2, 2026-06-22 (N=5·N=7 완료 + matched-footing 재집계 + A3a SD 정량화 반영)  
> **연구자**: Hyeongdo Lee  
> **상태**: 실험 본체 완료 (N=3/5/7 × KL ablation). 논문 재포지셔닝 중. A3b(학습-시점 SD 곡선) 실행 대기.  
> **v1 대비**: 핵심 서사 전환 — "NRPO가 M²GRPO를 이긴다(H1)" → **"H1은 동일 footing에서 기각, 기여는 Signal Degradation 규명 + KL의 critic-free drift 완화 + Laplacian/consensus 이론"**.

---

## 0. v1 → v2 변경 요약 (초안 대비 수정/추가/삭제)

> 이 절은 요청대로 "초안 대비 무엇을 고치고/더하고/뺐는지"를 한 표로 명시한다. 근거는 모두
> matched-footing 재집계(`docs/result_summary.md`, cross-check 7/7) 및 A3a/Laplacian 산출물.

| # | 항목 | v1 (초안) | v2 (현재) | 유형 | 근거 |
|---|------|-----------|-----------|------|------|
| 1 | **핵심 가설 H1** | "이웃 baseline이 더 sample efficient → NRPO > M²GRPO" (검증 기대) | **기각**: 어떤 동일 기준(best/final/last-win)으로도 NRPO ≤ M²GRPO | 수정 | result_summary §2 |
| 2 | **논문 contribution** | (a)NRPO (b)Laplacian (c)SD (d)benchmark | **(a)SD 규명(1순위) (b)KL이 drift ~2× 완화 (c)Laplacian/consensus(분자 한정) (d)N-scan robustness 곡선**; "벤치마크 우위"는 삭제 | 수정·삭제 | 00_director / 08_reviewer |
| 3 | **실험 결과 표** | N=3, final-reduction, cherry-picked footing | N=3/5/7, **best/final/last-win/drift 통일 footing**, ±std | 수정 | result_summary 전체 |
| 4 | **§2.3 동기 수치** | "MAPPO 74.7% vs M²GRPO 43.2% @50k(N=3)" | MAPPO 50k best 68.8 ≈ M²GRPO 1M best 73.0 → **M²GRPO가 ~20× 예산 필요**(sample-ineff. 동기는 유지, 수치 정정) | 수정 | result_summary §1–2 |
| 5 | **Signal Degradation** | 정성적 메커니즘 서술만 | **정량 증거 추가**: well-formed에서 σ·\|r−μ\| 7.6× 감소에도 \|A\| O(1) 유지, 증폭계수 3.6×, clip 3%→10.5% | 추가 | sd_metrics.md (A3a) |
| 6 | **KL regularization** | "Ablation 3" 한 줄 | **주효과로 승격**: drift gap no-KL 20.0pp → KL=.1 10.7pp(~2× 완화). 단 **KL=.01은 오히려 파국**(60.5pp) → 비단조 | 추가 | result_summary §2 |
| 7 | **Laplacian 동치** | "분자 = (L_rw r)_i" (범위 무표기) | **분자에만 동치** 명시 + 전체 advantage = $S^{-1}L_{rw}\mathbf r$(분모는 라플라시안 아님) + 스펙트럼/consensus 전체 유도 | 수정·추가 | nrpo-laplacian-consensus-derivation.md |
| 8 | **H3** | "connectivity↑ → 수렴↑"(양의 상관 기대) | **부분 성립**: PASS robustness는 N=5에서 3/3 전환·N=7 유지, 그러나 **정점 성능 N=5 포화, drift 단조 증가**(9.7→10.7→27.9pp) → 성능·안정성 **상충(비단조)** | 수정 | result_summary §2 + Laplacian §7.3 |
| 9 | **H2 (step vs episode)** | "T=50/100/200 비교 예정" | **미실행**(우선순위 강등). 정직하게 untested로 표기 | 수정 | 실험 부재 |
| 10 | **N-scan confound** | 무언급 | **agent-count confound 명시**: N 변경이 이웃수·총에이전트수·기하를 동시 변경 | 추가 | reviewer B7 |
| 11 | **시나리오/투고** | Best 30%/Mid 50%/Worst 20% | **실현 결과는 Mid에 수렴**(메커니즘/분석 논문). 타깃 RA-L/workshop/arXiv, 정직 프레임 | 수정 | 08_reviewer (Weak Reject 경계) |
| 12 | **상태/일정** | "Phase 5 진행 중(N=5 확장)" | 실험 완료, **논문화 단계**. A3a 완료, A3b 패치·검증 완료·재학습 대기 | 수정 | a3b-execution-plan.md |
| 13 | **Backbone 방침** | 무언급(암묵적 MLP) | **MLP 고정 방침 명시**(advantage 효과를 표현력과 분리하는 통제) + **Mamba는 향후 ablation(Abl-4)·Future Work**로 관리 | 추가 | m2grpo-formation-baseline-tasks.md 기본방침·D3 |

---

## 1. 연구 제목 및 한 줄 요약

**제목 후보 (v2 — 메커니즘 강조로 이동)**
- *Signal Degradation in Critic-Free Group-Relative MARL: A Neighbor-Relative Advantage for Swarm Formation* (1순위)
- *NRPO: Neighbor-Relative Policy Optimization — When the Group-Relative Baseline Collapses*
- *From Self-Baseline to Neighbor-Baseline: A Graph-Aware GRPO and Its Normalizer-Collapse Instability*

**한 줄 요약 (v2)**

> GRPO의 그룹 어드밴티지를 "같은 step의 공간 이웃 에이전트들"로 재정의한 NRPO를 제안하고, 이 구조가
> Graph Laplacian/consensus 동역학과 (분자 수준에서) 수학적으로 동치임을 증명한다. **NRPO는 동일 예산에서
> M²GRPO를 이기지 못하지만**, group-relative 정규화가 합의 도달 시 붕괴하며 z-score가 노이즈를 full-scale
> gradient로 증폭하는 **Signal Degradation** 현상을 규명하고, **KL-to-reference가 이 critic-free drift를 약 2배
> 완화함**을 보인다.

> v1의 "벤치마크 우위 주장"을 **삭제**하고, 음수 결과(H1 기각)를 메커니즘 기여로 전환한 것이 v2의 핵심.
> (정직 보고 원칙: matched footing으로만 비교, 미화된 우위 금지.)

---

## 2. 배경 및 동기

### 2.1 연구 갭

Swarm formation control에 GRPO를 적용한 논문은 2026년 4월 기준 **M²GRPO (Feng et al., arXiv:2604.19404 (2026.04))** 가 유일하다. G개 병렬 환경에서 동일 에이전트의 episodic return을 z-score 정규화해 critic 없이 multi-robot pursuit를 푼다. 두 구조적 한계를 가진다.

### 2.2 M²GRPO의 두 구조적 특징

**특징 (1): 그룹 = "자기 자신의 G개 환경"**

$$A^i_j = \frac{R^i_j - \bar{R}^i}{\mathrm{Std}_i(R) + \epsilon}, \quad \bar{R}^i = \frac{1}{G}\sum_{j=1}^{G} R^i_j$$

"$i$가 평소 자기 대비 잘했는가"만 측정 — 같은 환경에서 이웃 $k$의 기여가 $i$의 어드밴티지에 반영되지 않는다.

**특징 (2): Episode-level advantage → sparse credit**

누적 return $R^i_j$ 사용 → "어느 step이 좋았는가" 구분 불가. T=100 long-horizon formation에서 신호가 희박.

> v2 주의: 이 둘은 NRPO의 *동기*이자 가설의 출발점이지만, 아래 실험은 이 동기가 **벤치마크 우위로 이어지지
> 않음**을 보였다. 즉 "한계"라는 단정 대신 "설계 차이"로 서술한다.

### 2.3 실험적 동기 (정정된 수치)

critic-free episode-level의 sample-inefficiency는 유지되는 관찰이다. matched footing(`result_summary.md`)에서:

| 알고리즘 | best reduction | env-step 예산 |
|---------|---------------|--------------|
| MAPPO (centralized critic, GAE) | 68.8±8.6% | **50k** |
| M²GRPO (critic-free, episode-level) | 73.0±11.4% | **1,000k** |

→ M²GRPO는 MAPPO와 비슷한 수준에 도달하지만 **약 20배 많은 env steps**가 필요하다(GAE의 step-level dense
signal 부재). 이것이 step-level cross-agent advantage(=NRPO)를 시도할 *동기*다. (단, §5에서 NRPO가 이
동기를 성능으로 실현하지 못함을 본다.)

---

## 3. 핵심 아이디어 — NRPO

### 3.1 알고리즘 정의

$$\boxed{A^i_{j,t} = \frac{r^i_{j,t} - \mu^{\mathcal{N}(i)}_{j,t}}{\sigma^{\mathcal{N}(i)}_{j,t} + \epsilon}}$$

| 기호 | 정의 |
|------|------|
| $r^i_{j,t}$ | 환경 $j$, step $t$, 에이전트 $i$의 **즉시 보상** |
| $\mathcal{N}(i)$ | $i$의 공간 이웃 집합 |
| $\mu^{\mathcal{N}(i)}_{j,t}$ | 같은 step·환경 이웃들의 즉시 보상 **평균** |
| $\sigma^{\mathcal{N}(i)}_{j,t}$ | 이웃 즉시 보상 **표준편차** (← Signal Degradation의 발원지) |

**M²GRPO와의 구조 차이**:

| | M²GRPO | NRPO |
|--|--------|------|
| 그룹 정의 | $i$의 G개 환경 | 환경 $j$, step $t$의 이웃 에이전트들 |
| 비교 방향 | 행렬의 열 (자기 × 환경) | 행렬의 행 (에이전트 × 이웃) |
| Baseline 의미 | "내가 평소 받는 return" | "이웃이 지금 이 순간 받는 보상" |
| 시간 해상도 | Episode-level | **Step-level** |
| 그래프 연결 | 없음 | $L_{rw}$와 **분자 동치** (§4) |

### 3.2 설계 동기 ↔ 실측 결과의 1:1 대응 (정직판)

| M²GRPO 특징 | NRPO 설계 의도 | **실측 결과** |
|-----------|---------------|--------------|
| 그룹=자기 G traj → cross-agent credit 없음 | 그룹=이웃 → cross-agent credit 분리 | 분리되나 **벤치마크 우위로 미전환** (H1 기각) |
| Episode-level → sparse credit | Step-level → dense credit | dense하나 **분모 σ→0 시 노이즈 증폭**(SD) 부작용 |
| KL 정규화 부재 | KL-to-reference 추가 | **KL=.1이 drift ~2× 완화**(핵심 긍정 결과), 단 KL=.01은 파국 |
| 소규모 N 한정 | 이웃 그래프 sparse → N 확장 | N=5에서 3/3 전환, **N=7서 정점 포화·drift 증가** |

---

## 4. 이론적 근거 — Graph Laplacian 동치 (분자 한정)

> 전체 유도·증명·스펙트럼 해석·consensus 수렴은 **`docs/nrpo-laplacian-consensus-derivation.md`** 에 분리.
> 여기서는 명제와 v2의 정직한 범위 한정만 싣는다.

### 4.1 명제 (분자 동치)

비가중치·무향 그래프에서 $L_{rw}=I-D^{-1}A$에 대해, 이웃 평균 연산자 $P=D^{-1}A$가 행 확률 행렬이고
$(P\mathbf r)_i=\mu^{\mathcal N(i)}$이므로:

$$
r^i_{j,t}-\mu^{\mathcal{N}(i)}_{j,t}=\big((I-P)\mathbf r_{j,t}\big)_i=(L_{rw}\,\mathbf r_{j,t})_i.
$$

**증명 골자**: $(L_{rw}\mathbf r)_i = 1\cdot r_i + \sum_{k\in\mathcal N(i)}(-\tfrac1{d_i})r_k = r_i-\tfrac1{d_i}\sum_{k\in\mathcal N(i)}r_k = r_i-\mu^{\mathcal N(i)}$ (전 단계 근거는 derivation 문서 §3).

### 4.2 핵심 정정 — 동치는 **분자에만** 성립

전체 어드밴티지는 $S=\mathrm{diag}(\sigma^{\mathcal N(i)}+\epsilon)$에 대해

$$
\mathbf A = S^{-1}L_{rw}\,\mathbf r.
$$

분모 $S$는 이웃 보상의 *2차 통계*에 의존하는 **비선형·데이터 의존 정규화로, 라플라시안의 일부가 아니다.**
v1이 "분자=라플라시안"만 말하고 넘어간 부분을 v2는 명시적으로 한정한다. 이 한정이 (i) 증명의 정확성과
(ii) 분모가 만드는 불안정성(=Signal Degradation)을 별개 발견으로 분리하는 근거다.

### 4.3 Consensus 동역학 + 의의 (요약)

$\dot{\mathbf r}=-L_{rw}\mathbf r \Rightarrow -\dot r_i = r_i-\mu^{\mathcal N(i)}$ 이므로 세 해석이 한 수식에서 만난다:

$$
\underbrace{r^i-\mu^{\mathcal N(i)}}_{\text{① NRPO 분자/상대기여}}=\underbrace{(L_{rw}\mathbf r)_i}_{\text{② 1-hop 고역통과 필터}}=\underbrace{-\dot r^i|_{\dot{\mathbf r}=-L_{rw}\mathbf r}}_{\text{③ consensus}}.
$$

- **스펙트럼 의의**: $L_{rw}\mathbf 1=0$ → 어드밴티지는 "팀 공통 보상(합의/DC 성분)을 제거하고 이웃 대비
  초과 기여만" 남기는 **그래프 고역통과 필터**다.
- **SD 예측**: formation 유지 → $\mathbf r\to c\mathbf 1$(커널) → 분자→0 *동시에* 분모 σ→0 → z-score가
  $0/0$ 노이즈로(§5.5). 즉 Laplacian 동치가 SD의 **필연성**을 설명한다.
- **H3 설명**: 이웃↑ → Fiedler $\lambda_2$↑ → 합의 빠름 → σ **조기** 붕괴 → drift **조기**(§5.6의 N=7 관측과 일치).

---

## 5. 실험 결과 (matched footing, 2026-06 재집계)

> 출처: `docs/result_summary.md` — 모든 지표를 동일 소스(tensorboard `eval/formation_error` 곡선)에서
> 재계산. Best=곡선 최저점, Final=마지막 eval, Last-win=마지막 3 eval 평균, Drift=Final−Best.
> ⚠️ MAPPO만 50k(500ep, single env), 나머지 1M(G=10) — 예산 상이(주의).
> ⚠️ **Backbone 고정 방침**: 아래 전 실험은 **MLP(hidden=64, 2-layer)** policy backbone으로 통일했다.
> 이는 의도된 통제(controlled comparison)로, **advantage estimator(self vs neighbor, episode vs step)의
> 효과를 backbone 표현력과 분리**하기 위함이다(방침 출처: `docs/m2grpo-formation-baseline-tasks.md` 기본
> 방침·D3). Mamba 등 표현력 강한 backbone은 **향후 ablation으로 분리 평가**한다(§7.3 Abl-4, §9 Future Work).

### 5.1 N=5 핵심 비교 (best reduction %, mean±std)

| 알고리즘 (N=5) | Best | Last-win | Final | Drift gap (pp) | PASS best | PASS final |
|---------------|------|----------|-------|----------------|:---------:|:----------:|
| MAPPO (50k) | 68.8±8.6 | 63.0±12.1 | 64.2±12.5 | 4.6±6.5 | 3/3 | 3/3 |
| **M²GRPO (1M)** | **73.0±11.4** | **68.6±13.1** | **67.8±14.8** | 5.2±4.0 | 3/3 | 2/3 |
| NRPO+KL=.1 (1M) | 72.2±6.1 | 61.3±8.4 | 61.6±10.1 | **10.7±4.3** | 3/3 | 2/3 |
| NRPO no-KL | 44.9±9.5 | 16.0±6.8 | 24.9±18.5 | 20.0±9.8 | 1/3 | 0/3 |
| NRPO+KL=.01 | 44.8±10.9 | −12.3±64.4 | −15.7±65.5 | **60.5±69.2** | 1/3 | 0/3 |

**판독 (정직)**:
- **H1 기각**: NRPO+KL=.1은 best에서 M²GRPO와 **동률(72.2 vs 73.0, std 내)**, final에서 **열세(61.6 vs 67.8)**,
  drift **2배(10.7 vs 5.2)**. 어떤 기준으로도 우위 없음. MAPPO는 50k만으로 양자와 std 내.
- **KL의 효과(핵심 긍정)**: no-KL→KL=.1로 best 44.9→72.2, drift 20.0→10.7pp(≈2× 완화). **그러나 KL=.01은
  오히려 파국**(drift 60.5pp, seed1 final −108%) → **KL 계수는 충분히 커야 하고 중간값은 불안정**(비단조).

### 5.2 N-scan robustness 곡선 (best reduction %, KL=0.1)

| N | 이웃 수 | Best (avg) | 최저 시드 | Drift gap (pp) | PASS best | PASS final |
|---|--------|-----------|----------|----------------|:---------:|:----------:|
| 3 | 2 | 60.1±11.5 | 46.8 | 9.7±12.5 | 2/3 | 1/3 |
| **5** | 4 | **72.2±6.1** | 63.8 | 10.7±4.3 | 3/3 | 2/3 |
| 7 | 6 | 66.6±7.4 | 58.9 | **27.9±2.6** | 3/3 | 0/3 |

- **Robustness 전환은 N=5에서** 발생(2/3→3/3)하고 N=7에서도 유지 → "N↑ → 통과 견실성↑" **성립**.
- **정점 성능은 N=5 포화**(N=7 소폭 하락) + **drift 단조 증가**(9.7→10.7→27.9) → 성능·안정성 **상충**.
- **N=7 final PASS 0/3**: best는 좋지만 모두 학습 후반에 크게 drift. §4.3 Laplacian 설명과 정합.
- ⚠️ **confound**: N 변경은 이웃 수뿐 아니라 총 에이전트 수·formation 기하를 동시에 바꾼다(연결도 단독 효과 아님).

### 5.3 시드별 상세 (대표 N=5 KL=0.1)

| Seed | Init | Best (ep) | Final | Drift | Best red. | Final red. |
|------|------|-----------|-------|-------|-----------|------------|
| 0 | 0.844 | 0.187 (650) | 0.261 | 0.074 | **77.8%** | 69.1% |
| 1 | 0.853 | 0.213 (550) | 0.269 | 0.057 | **75.1%** | 68.4% |
| 2 | 0.871 | 0.315 (450) | 0.459 | 0.144 | **63.8%** | 47.2% |

(전체 21-run 시드별: `result_summary.md` §3.)

### 5.4 Sample efficiency 곡선 — v1 대비 정정

v1의 "50k에서 NRPO ≈0%"는 N=3 초기 탐색 leftover 기준이었다. v2 기준(N=5, matched): NRPO는 충분한 예산
(1M)에서야 M²GRPO 수준 best에 도달하나 **drift가 더 커 final이 밀린다**. → NRPO는 sample efficiency를
*개선하지 못했다*. (이는 음수 결과로 정직하게 보고.)

### 5.5 핵심 발견 — Signal Degradation (정량화, A3a)

NRPO에서 두드러지는 group-relative 정규화 붕괴 현상:

$$\text{좋은 정책}\to r^k\text{ 유사}\to \sigma(\{r^k\})\to 0\to A^i=\frac{\text{noise}}{\sigma+\epsilon}\to\text{증폭}\to\text{drift}$$

**A3a 정량 증거** (N=5 β=.1 best.pt 롤아웃 40ep, `sd_metrics.md`):

| 조건 | 이웃 σ | \|r−μ\| | **\|A\|** | 증폭계수 $1/(\sigma+\epsilon)$ | % clipped |
|------|--------|---------|-----------|-------------------------------|-----------|
| poorly-formed (err 상위 25%) | 0.514 | 0.604 | 1.31 | 4.7 | 3.0% |
| well-formed (err 하위 25%) | 0.076 | 0.079 | **1.40** | 16.9 | 10.5% |

→ formation이 좋아지면 보상 차 \|r−μ\|가 **7.6배 감소**하는데도 advantage \|A\|는 **O(1)로 유지**(z-score
스케일 불변=증폭), 증폭계수 3.6× 증가, clip 비율 3%→10.5%. **노이즈 수준 보상차가 full-scale gradient로
되돌아와 policy drift를 유발**한다.

**일반화(M1, reviewer 반영)**: SD는 "NRPO 고유"가 아니라 **group-relative normalizer가 그룹 내 분산
붕괴 시 노이즈를 증폭하는 일반 현상**이며, step-level NRPO가 그 *가장 선명한 사례*다(PopArt 등 정규화
계열과 같은 계통).

### 5.6 KL이 SD를 완화하는 메커니즘

- log_std 항이 σ를 ref 근처로 고정 → 분모 붕괴 억제.
- mean 항이 정책 평균 drift 억제.
- 실측: drift gap no-KL 20.0pp → KL=.1 10.7pp. 단 **KL=.01은 약해서 seed1 발산**(60.5pp) — 완화는 비단조.
- (인과의 *동역학적* 증거 = 학습-시점 σ/grad-norm 곡선은 **A3b에서 검증 예정**, §7.)

---

## 6. 가설 검증 현황 (verdict)

### H1 — 이웃 baseline이 self-baseline보다 sample efficient하다
**판정: 기각(reject).** N=3/5/7 어디서도 동일 footing에서 NRPO가 M²GRPO를 능가하지 못함. best 동률,
final·drift 열세. → 기여를 순위가 아닌 메커니즘으로 전환(§5.5–5.6).

### H2 — Step-level이 episode-level보다 long-horizon에서 유리하다
**판정: 미검증(untested).** T=50/100/200 sweep 미실행(우선순위 강등). step-level의 dense credit은 §2.3에서
간접 동기로만 확인. **향후 과제**(필요 시 NRPO vs NRPO-episode ablation으로 직접 검증).

### H3 — 이웃 연결도(Fiedler value)와 학습이 양의 상관
**판정: 부분 성립(partial).** robustness(PASS) 측면은 N=5에서 3/3 전환·N=7 유지로 성립. 그러나 **정점 성능은
N=5 포화, drift는 단조 증가** → naive "연결도↑ → 더 좋음"은 **거짓**, 실제로는 성능·안정성 **상충(비단조)**.
Laplacian 이론(§4.3)이 이 상충(빠른 합의 → 조기 σ 붕괴)을 설명. ⚠️ agent-count confound 잔존.

---

## 7. 남은 작업 (v2 기준)

> 실험 본체(N=3/5/7 × KL)는 완료. 남은 것은 **논문화 + SD 인과 강화**다.

### 7.1 A3b — 학습-시점 SD 인과 곡선 (실행 대기, ~3 GPU-h)
- **목적**: SD→drift를 *수렴된 best.pt 상관*(A3a)에서 *학습 중 동역학 인과*로 승격(reviewer M2 해소).
- **방법**: per-update로 `nbr_σ / adv_std / grad_norm / log_std` 로깅(β=0 vs 0.1 × 3 seed). **로깅 read-only →
  원래 best(77.8/75.1/63.8) 재현이 전제**(기존 표 불변).
- **상태**: Phase 1(로깅 패치 TDD, `tests/test_nrpo.py` 38/38) + Phase 2(무영향·재현성 검증) **완료**.
  재학습은 사용자 실행 대기. 계획서: `docs/a3b-execution-plan.md`.

### 7.2 논문 최종화
- EN 논문은 H1-기각 프레임으로 **재포지셔닝 완료**(10p). 남은 일: **8p fit**(KAIA 제한) + A3b figure 통합 +
  KO 논문 동기화(미반영).
- 데이터 그림 3종(`fig_sd/fig_curves/fig_nsize`) 생성·삽입 완료. `fig:concept`(도식)만 placeholder.

### 7.3 (선택) 추가 ablation
| Ablation | 내용 | 목적 | 우선순위 |
|---------|------|------|:-------:|
| Abl-1 이웃 정의 | Full vs Role-based(팔로워끼리) | N=3 한계 원인 분리 | 중 |
| Abl-2 Step vs Episode | NRPO vs NRPO(episode) | **H2 직접 검증** | 중 |
| Abl-3 KL sweep | β∈{0,.01,.05,.1,.3} | KL 비단조성 정밀화 | 하 |
| **Abl-4 Backbone** | **MLP(현재 고정) vs Mamba** | **표현력 향상이 advantage estimator 효과와 독립인지 분리** | 하 |

> **Abl-4 배경(backbone 통제 방침)**: 현재 전 실험은 MLP(hidden=64, 2-layer)로 고정돼 있다(§5 setup 노트).
> `docs/m2grpo-formation-baseline-tasks.md`의 기본 방침대로 **MLP로 (MA)GRPO·NRPO advantage의 효과를
> 먼저 독립적으로 확인**한 뒤, Mamba 같은 시퀀스 backbone은 *나중에* 추가해 그 향상이 advantage 재정의와
> 분리되는 효과인지 본다. 이렇게 미루는 이유는 backbone을 함께 바꾸면 "성능 변화가 advantage 때문인지
> backbone 때문인지" 교란(confound)되기 때문이다. 단, **Signal Degradation은 분모 σ→0에서 발생하는
> 정규화 현상이라 backbone 표현력으로 사라질 것으로 기대하지 않는다** → Abl-4는 *성능* 향상 가능성을 보되
> SD 결론을 뒤집지는 않을 것이라는 가설과 함께 둔다(검증 필요).

---

## 8. 결과 시나리오 — 실현값

> v1은 Best/Mid/Worst 사전 확률을 제시했다. v2는 **실현된 결과가 Mid에 수렴**했음을 기록한다.

- **실현(≈v1 Mid)**: N≥5에서 NRPO는 벤치마크 우위 없음. 그러나 **Signal Degradation 규명 + KL drift 완화 +
  Laplacian/consensus 이론**이 contribution. → **RA-L / workshop / arXiv** 정직 프레임.
- 적대적 리뷰 판정: **Weak Reject(경계선)** — SD를 상관에서 인과로 올리는 A3b와 8p fit이 게재 가능성의 관건.
- v1 Best(sample-eff 30%+ 개선 + OOD 우위)는 **미실현**. v1 Worst(전 setting 무우위 → benchmark paper)도
  아님 — 메커니즘 기여가 있어 단순 벤치마크 논문보다 강함.

---

## 9. 논문 구성 (v2 — 재포지셔닝)

```
Title: Signal Degradation in Critic-Free Group-Relative MARL (NRPO)

1. Introduction
   - Swarm formation as cooperative MARL; GRPO의 multi-agent 확장(M²GRPO)
   - Contribution(정직판):
       (a) NRPO: step-level neighbor-relative advantage (group 재정의)
       (b) Signal Degradation 규명 — group-relative normalizer collapse (정량)
       (c) KL-to-reference가 critic-free drift를 ~2× 완화 (+ KL 비단조성)
       (d) Laplacian/consensus 동치(분자) + N-scan robustness 곡선
       (※ "벤치마크 우위" 주장 없음 — H1 기각을 명시)

2. Background — MDP/Dec-POMDP/CTDE; GRPO & extensions; Graph Laplacian/consensus

3. NRPO Algorithm
   3.1 Neighbor-relative advantage
   3.2 Graph Laplacian 동치 (분자 한정) + consensus
   3.3 Signal Degradation: normalizer collapse 메커니즘 (+ z-score noise model)
   3.4 Pseudocode

4. Experiments (matched footing)
   4.1 Setup: V-formation, N=3/5/7 (MAPPO는 reference-only, budget 상이 명시)
   4.2 Main results: NRPO ≤ M²GRPO (H1 기각) + N-scan robustness
   4.3 KL ablation (no-KL/.01/.1; 비단조)
   4.4 Signal Degradation 분석 (A3a 증폭 + A3b 학습-시점 인과)

5. Discussion (성능·안정성 상충, confound, normalizer collapse 일반성)
6. Conclusion + Future Work (H2, role-based graph, OOD, Mamba backbone ablation)
```

---

## 10. 관련 문서

| 문서 | 역할 |
|------|------|
| `docs/nrpo-laplacian-consensus-derivation.md` | **(신규)** Laplacian 동치 전체 유도 + 스펙트럼 + consensus + SD 연결 |
| `docs/nrpo-laplacian-proof.md` | 동치 증명 골격(짧은 버전) |
| `docs/result_summary.md` | **(신규)** matched-footing 재집계 — 본 제안서 §5의 1차 출처 |
| `docs/sd_metrics.md` | **(신규)** Signal Degradation 노이즈 증폭 정량(A3a) |
| `docs/a3b-execution-plan.md` | **(신규)** 학습-시점 SD 인과 곡선 실행 계획 |
| `docs/paper-en/` | 재포지셔닝된 영어 논문(H1-기각 프레임) |
| `docs/graph-laplacian-intuition.md` | 라플라시안 스펙트럼·Fiedler 직관 |
| `CLAUDE.md` | 코드베이스 현황 + 실험 결과 요약 |

---

## 11. 연구 일정 (v2 업데이트)

| 주차/단계 | 작업 | 상태 |
|------|------|------|
| Week 1–3 | 환경 + MAPPO + M²GRPO + NRPO(N=3) | ✅ 완료 |
| Week 4 | N=5 + KL ablation | ✅ 완료 (KL=.1 3/3) |
| Week 5 | N=7(H3) + matched-footing 재집계 | ✅ 완료 (H1 기각 확정) |
| Week 6 | Signal Degradation 정량(A3a) + Laplacian 전체 유도 | ✅ 완료 |
| **현재** | **논문 재포지셔닝 + A3b(학습-시점 SD)** | 🔄 A3b 패치·검증 완료, 재학습 대기 |
| 다음 | 8p fit + A3b figure + KO 동기화 | 🔲 예정 |

**투고 목표**: arXiv preprint → RA-L / MARL workshop. (정직 프레임: 음수 H1 + 메커니즘 기여.)

---

> **정직성 노트**: 본 v2는 matched footing(`result_summary.md`, cross-check 7/7)만을 비교 근거로 쓰며,
> v1의 cherry-picked 우위(NRPO best vs M²GRPO final) 주장을 폐기했다. 모든 약점(H1 기각, drift, KL 비단조,
> confound, H2 미검증)을 메커니즘/한계로 명시한다.
