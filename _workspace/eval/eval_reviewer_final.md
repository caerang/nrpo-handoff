# 종합 심층 리뷰 · 논문 가치 최종 판정 (Critical Reviewer)

> 평가자: critical-reviewer (생성-검증 루프의 '검증' 담당)
> 평가일: 2026-06-11
> 종합 대상: eval_strategist.md / eval_surveyor.md / eval_architect.md (Wave 1)
> 직접 교차검증: docs/paper-draft.md, CLAUDE.md, comparison-3way-mappo-m2grpo-nrpo.md, nrpo-laplacian-proof.md
> 방법: 세 전문가 평가 정독 → 초안 적대적 통독 → 핵심 쟁점 4건(best/final 비대칭, H1 기각, Laplacian 과장, GRPO-GCC 선점) 원자료 직접 대조

---

## 종합 평결 (게재 추천 등급 + 한 단락)

**게재 추천 등급: 강한 거절 (Strong Reject) — 현재 초안 기준. 단, "방법/분석 논문"으로 재포지셔닝 + 핵심 실험 4건 보강 시 워크숍~RA-L 수준으로 회생 가능.**

현재 초안은 top-tier는 물론 중위 학회(ICRA/IROS)에서도 desk-reject에 준하는 단일 치명 결함을 메인 결과표에 내장하고 있다: **NRPO만 best eval로, 두 baseline은 final eval로 보고하여 "72.2% > 67.8%"라는 핵심 우위 주장을 만든 비대칭 비교**다. 이것은 단순한 약점이 아니라 *과학적 부정직의 외형*을 띤다 — 리뷰어는 표 하나만 보고 신뢰를 철회한다. 더 나쁜 것은, 초안 자체(§5.4)가 동일 기준(final)에서 NRPO(61.6%)가 M²GRPO(67.8%)에 **진다**는 데이터를 이미 보유·노출하고 있다는 점이다. 즉 메인 claim은 저자 자신의 표에 의해 반박된다. 그럼에도 이 연구에는 **하나의 진짜 자산**이 있다 — Signal Degradation(step-level neighbor-relative advantage 고유의 실패 모드)의 발견·수식적 특성화와 analytical Gaussian KL 처방. 세 전문가가 만장일치로, 그리고 내 독자 검증으로도 이것이 유일하게 데이터가 지지하는 방어 가능한 기여다. **결론: 성능 우위 논문으로는 죽었고, 메커니즘 분석 논문으로는 살릴 수 있다.** 단, 그 회생조차 σ 직접 측정·이웃 ablation·seed 확대라는 미실행 실험에 달려 있으며, 현재 보유 데이터만으로는 어떤 venue도 어렵다.

**5점 척도 종합: 1.8 / 5.0** (전문가 평균 2.16보다 낮게 매김 — 이유는 아래 "독자 판단" 참조)

---

## 세 평가 종합 — 합의된 치명 약점 / 상충점 / 내 교차검증 결과

### 세 전문가가 만장일치로 합의한 치명 약점 (= 진짜 reject 사유)

| # | 합의 약점 | strategist | surveyor | architect | 내 직접 검증 |
|---|----------|:--:|:--:|:--:|:--:|
| 1 | **best/final 비대칭 비교 = 구조적 cherry-picking** | ✓ Top1 | (범위 밖) | ✓ Top1 | **확인·강화** |
| 2 | **H1(sample efficiency)이 데이터로 기각됨** | ✓ | — | ✓ | **확인** |
| 3 | **Laplacian "동치"가 사소(정의 재서술)한데 Theorem으로 과장** | ✓ Top3 | (방어자산으로 봄·상충) | — | **확인** |
| 4 | **통계 부재(seed 3, std·검정 없음), 4.4%p를 "surpass"로 단정** | ✓ | ✓ | ✓ | **확인** |
| 5 | **진짜 기여(Signal Degradation)가 사전 가설 H1~H3 밖에 있음 → 기여 재정렬 필요** | ✓ Top2 | ✓ (방어자산) | ✓ | **동의** |
| 6 | **H2·H3 미실행인데 narrative에 끌어다 씀** | ✓ | — | ✓ | **확인** |

→ **6개 합의 약점 중 1·2·4는 메인 claim을 직접 무너뜨린다.** 세 전문가가 독립적으로 같은 결론에 도달했다는 사실 자체가 이 약점들의 견고함을 방증한다.

### 전문가 간 상충점 (내가 판정)

**상충 1 — Laplacian 동치의 가치.**
- strategist: "사소(trivial)하다, Theorem→Remark 강등하라" (약점)
- surveyor: "NRPO 고유성의 *진짜 핵*, GRPO-GCC에 없는 방어선" (자산)
- **내 판정 (strategist 손)**: 둘 다 부분적으로 옳지만 strategist가 더 정확하다. 동치 *증명 자체*는 nrpo-laplacian-proof.md §3을 직접 검증한 결과 $L_{rw}=I-D^{-1}A$의 한 줄 전개에 불과하다 — "이웃 평균을 뺀다 = random-walk Laplacian을 곱한다"는 동어반복이다. 이것을 contribution 1의 "equivalence proof"로 내세우면 reviewer가 "정의의 재서술을 정리라 부른다"고 깎는다. **그러나 surveyor의 통찰도 부분적으로 맞다**: 동치 자체가 아니라 "consensus 제어이론과의 *연결*"이 GRPO-GCC와의 차별화에 유용하다. 정답은 **동치는 Motivation/Remark로 강등하되, consensus 연결은 framing으로 살린다**. 단 §3.2 Corollary("보상 편차 advantage가 formation consensus를 driving한다")는 *상태 벡터 x를 수렴시키는 consensus*와 *보상 벡터 r을 baseline으로 쓰는 NRPO*의 객체 불일치를 넘는 비약이며(strategist 지적 정확), policy gradient라는 비자명한 매개를 무시한다. 이 점프를 메우는 convergence류 정리가 없으면 "수학적 다리"는 수사에 머문다.

**상충 2 — 갭/참신성의 생사.**
- strategist: 주제·타이밍 타당, publishability 성립 (3.5/5)
- surveyor: 갭은 실재하나 핵심 메커니즘(공간 이웃 group-relative)이 GRPO-GCC(2510.08607)에 8개월 선점됨, 위험도 中-高
- **내 판정**: 상충이 아니라 *층위가 다르다*. strategist는 "응용 갭(formation×GRPO)"의 신선함을 봤고, surveyor는 "알고리즘 갭(공간 이웃 advantage)"의 선점을 봤다. 둘 다 맞다. 결론: **응용 갭은 열려 있으나(약한 novelty), 알고리즘 핵심은 부분 선점됐다(강한 위협).** surveyor가 더 결정적이다 — 현재 초안 §7 Related Work에 GRPO-GCC·STAS·GiGPO가 *통째로 누락*되어 있어(내가 §7 직접 확인), 이 상태로는 "선행 미숙지"로 reject당한다.

### 내가 직접 교차검증한 4대 쟁점 (원자료 대조)

**[검증 1 — best/final 비대칭: 확인, 그리고 전문가보다 강하게 입증 가능]**
초안 §5.1을 직접 읽음: *"NRPO: best eval; MAPPO/M²GRPO: final eval."* — 명문화된 비대칭. 그리고 §5.4 표가 결정타다:

| | Best eval | Final eval |
|--|--|--|
| NRPO+KL=0.1 | 72.2% | **61.6%** |
| M²GRPO | ~68% | **67.8%** |

→ **동일 기준(final)으로 보면 NRPO 61.6% < M²GRPO 67.8%. NRPO가 진다.** architect는 "M²GRPO best≈73-74%로 맞추면 우위 소멸"이라 했는데(N=5 best는 이 문서들에 직접 tabulate되지 않아 학습곡선 추정), **나는 더 강한 근거를 찾았다: M²GRPO best를 추정할 필요도 없이, 저자 자신의 final-vs-final 표가 이미 NRPO 패배를 보여준다.** 메인 claim "surpassing M²GRPO by 4.4pp"는 저자의 §5.4 표에 의해 자가 반박된다. **이것이 이 논문의 단일 최대 결함이다.**

**[검증 2 — H1 기각: 확인]**
comparison-3way §3.2~3.5를 직접 대조: 50k(NRPO −26.6% vs M²GRPO 43.2% vs MAPPO 74.7%), 100k(15.9% vs 50.5%), 500k(−47.9% vs 65.4%), 1000k(54.1% vs 69.6%). **모든 시점에서 NRPO가 두 baseline에 패배.** H1("이웃 baseline이 self-baseline보다 sample efficient")은 sample-efficiency 정의로 명백히 기각이다. 초안은 평가 기준을 "1000k에서의 best peak"로 옮겨 "조건부 성립"으로 재서술했다(§6.2) — architect가 명명한 "goalpost 이동"이 정확하다.

**[검증 3 — Laplacian 과장: 확인]** (상충 1에서 판정 완료) nrpo-laplacian-proof.md §3은 정확하나 사소하다. §6의 "행동 독립성 가정"은 정직하게 명시되어 있으나(미덕), 초안 본문 §3.2에는 이 전제가 노출되지 않아 reviewer 공격 표면이 된다.

**[검증 4 — GRPO-GCC 선점: surveyor 신뢰, 단 잔여 불확실성 명시]**
나는 GRPO-GCC 원문을 직접 fetch하지 않았다(surveyor가 PDF 일부만 추출, advantage 수식 미확보). surveyor의 "공간 이웃 group-relative advantage 선점" 판단은 abstract+토픽요약 기반이며, **step/episode 여부가 미확정**이다. 따라서 이 위협은 *실재 가능성 높음*이나 *집필 전 본문 정독으로 확정 필요*하다(surveyor도 동일 권고). 그러나 위협의 존재만으로도 Related Work 보강은 무조건 필요하다 — 누락 자체가 reject 사유.

---

## Major Issues (각 [근거|개선안])

### M1. 메인 결과표의 best/final 비대칭 비교 — 신뢰성 붕괴 [치명·최우선]
- **근거**: §5.1("NRPO: best eval; MAPPO/M²GRPO: final eval"), §5.2 메인표, Abstract("surpassing M²GRPO 67.8%"), §6.3, §8 결론 4번. §5.4가 동일기준(final)에서 NRPO 61.6% < M²GRPO 67.8%임을 자가 노출.
- **왜 치명적**: 비대칭 측정으로 우위를 인공 생성. 저자 자신의 표가 반박. top-tier·중위 학회 공통 desk-reject 신호.
- **개선안**: (a) 모든 방법을 **단일 기준(final eval 또는 last-K eval 평균)**으로 재집계. (b) best eval을 쓰려면 *전 방법에 동일 적용*. (c) best-final gap은 "안정성" 보조지표로 분리 보고. (d) 통일 후 우위가 사라지면(거의 확실) 메인 claim을 "성능 우위"에서 철회하고 "동등 성능 + 메커니즘 기여"로 교체. **이 하나를 안 고치면 나머지 보강은 무의미하다.**

### M2. 핵심 가설 H1의 기각을 정면 인정하지 않고 goalpost 이동 [치명]
- **근거**: comparison-3way §3.2~3.5(전 시점 NRPO 패배), 초안 §6.2가 평가 기준을 best peak로 이동.
- **개선안**: H1을 정직하게 **기각으로 보고**하라("step-level neighbor advantage는 sample efficiency를 개선하지 않으며, 오히려 critic-free 비용으로 초기 20배 열위"). SKILL.md 원칙 "실패도 contribution" — 기각을 Signal Degradation 발견의 *동기*로 재서사화하면 손실이 아니라 자산이 된다.

### M3. 통계적 무근거 — seed 3, std·유의성 검정 전무 [치명]
- **근거**: §5.2 전 표(평균만), §5.3. NRPO+KL(77.8/75.1/63.8) std≈±7pp, M²GRPO(75.3/80.9/47.1) std≈±18pp → 신뢰구간 완전 중첩. 4.4pp 차이는 n=3에서 무의미.
- **개선안**: seed **≥5(이상 8~10)**, 평균±std + Welch t-test 또는 Mann-Whitney U. 학습곡선에 분산 밴드. 4.4pp가 검정에서 살아남는지 판정 — 살아남지 못할 가능성이 높음.

### M4. 비대칭 샘플 예산 — MAPPO 50k vs NRPO/M²GRPO 1000k를 같은 표에서 비교 [Major]
- **근거**: §5.1 env_steps 열(50k vs 1000k), §5.4 표 "MAPPO @1000k = N/A".
- **개선안**: MAPPO를 **1000k로 재실행**하여 §5.4의 "N/A" 셀을 채워라. MAPPO는 50k에서 이미 64.2%이므로 1000k에서 더 높을 개연성이 크고, 그러면 "NRPO 최고"가 무너진다. 이 셀 없이 "NRPO > MAPPO"는 비대칭 예산 인공물.

### M5. 진짜 기여(Signal Degradation)의 핵심 변수 σ^N(i)가 직접 측정되지 않음 [Major — 회생 경로의 핵심]
- **근거**: §4.4 증거가 전부 *간접*(best-final gap, 발산 일화). 핵심 주장 "σ^N(i)→0"의 직접 측정·플롯 부재.
- **개선안**: 학습 중 σ^N(i) 추이를 **로깅·플롯**하여 (a) best 도달 후 σ 붕괴, (b) KL이 σ 유지, (c) N↑로 σ 덜 붕괴를 직접 제시. 이 곡선이 없으면 reviewer는 "정말 std 붕괴가 원인인가, 단순 과적합/lr 문제인가"를 의심한다. **메커니즘 논문으로 회생하려면 이것이 일차 증거가 되어야 한다.**

### M6. NRPO 정체성을 검증하는 이웃 ablation 부재 [Major]
- **근거**: §3.5·코드(`make_neighbor_graph`가 'full' 외 raise). NRPO 핵심 novelty가 "공간 이웃 그룹"인데 full graph 하나만 구현 → "이웃 비교가 효과의 원인인가"를 분리 못 함.
- **개선안**: 고정 N에서 full vs role-based vs ring(또는 self-only≈M²GRPO) 비교. + degree 고정 λ₂ 분리(C8(1,2) vs C8(1,3)). 이것이 NRPO의 존재 이유를 증명하는 필수 ablation.

### M7. Related Work 치명적 누락 — GRPO-GCC·STAS·GiGPO 전무 [Major]
- **근거**: 초안 §7 직접 확인 — GRPO의 multi-agent/spatial 확장 클러스터 통째 누락.
- **개선안**: (a) **GRPO-GCC(2510.08607)** 본문 정독 후 명시적 차별화 문단("우리는 (i)연속제어 formation, (ii)step-level, (iii)Laplacian 동치로 확장"). (b) **STAS** — "STAS의 spatial=에이전트차원/Shapley/critic, NRPO=물리 이웃/critic-free" 선긋기. (c) **GiGPO(NeurIPS'25)** — "step-level이 새롭다" 톤 제거. (d) M²GRPO 식(5)를 직접 인용하며 "abstract의 'across agents' 표현과 달리 정규화 축은 환경 G"임을 각주로 선제 방어.

### M8. Laplacian "동치 증명"의 Theorem 과장 + Corollary의 객체 불일치 비약 [Major]
- **근거**: §3.2 "Theorem/Proposition" + contribution 1 "equivalence proof". §3.2 Corollary가 보상-편차 advantage를 formation consensus driving으로 단정.
- **개선안**: "prove equivalence"→"interpret as 1-hop Laplacian filtering"으로 동사 강등. Theorem→Remark/Motivation. consensus 연결은 framing으로 유지하되 "상태 수렴 vs 보상 baseline" 객체 차이를 명시. 진짜 이론 기여를 원하면 "NRPO advantage로 PG를 따를 때 formation error 기댓값이 단조 감소" 류 convergence 명제 추가(없으면 유비임을 인정).

### M9. 단일 자체제작 환경 + λ₃=0 의존성 [Major — 외적 타당성]
- **근거**: §A.3(VFormationEnv 단일), §4.2(Signal Degradation 조건이 λ₃=0에 구조적 의존), 전 실험 λ_forward=0.
- **개선안**: (a) 표준 벤치마크 1개(MPE simple_spread/formation, PettingZoo) 추가로 환경 특수성 위협 완화. (b) **λ₃>0 실험** — Signal Degradation이 λ₃=0 가정에 결정적으로 의존하므로, λ₃>0에서 σ 붕괴·결론이 유지되는지 검증. 유지 안 되면 "결론이 특정 reward shaping의 인공물"이 되어 치명적.

---

## Minor Issues / Nits

### Minor
- **m1.** §4.3 표가 "M²GRPO/MAPPO에 Signal Degradation 없음"을 단정하나 directly 측정 안 함(M5와 연동). → 세 방법 모두 σ^N(i) 또는 등가 신호를 측정해 대조.
- **m2.** §5.5 entropy Δ를 "학습 속도"로 해석하나, 낮은 Δ가 "안정"인지 "정체"인지 모호(NRPO noKL Δ=0.08을 stagnant, NRPO+KL Δ=0.28을 controlled로 *사후* 명명). → 명확한 학습속도 지표(50% 도달 step, AUC)로 교체.
- **m3.** §6.2와 §6.4가 "왜 M²GRPO(episode)가 유리/왜 NRPO(step)가 우월"을 같은 데이터로 양립 주장 → 분석 일관성 훼손. 한 narrative로 통일.
- **m4.** N=3→N=5에서 NRPO(noKL)가 54.1%→44.7%로 *악화*되는데(§5.2), "N↑→안정↑" 메인 narrative와 모순. 사후 설명(task 난이도/lr_decay)만 있고 통제 실험 없음. → 정면 분석 또는 narrative 수정.
- **m5.** 리더 reward = −평균 팔로워 오차(§2.1, CLAUDE.md §11)가 NRPO 이웃 비교의 분자·분모를 구조적으로 교란. Seed 1 발산이 알고리즘 탓인지 reward 결합 탓인지 미분리. → 리더를 이웃 그래프에서 제외한 통제 실험.
- **m6.** Independent PPO lower-bound가 설계 문서에 명시됐으나 미실행. → 저비용(0.5일) 추가.
- **m7.** requirements 정확 버전 핀 미기재, `results/` leftover 디렉토리 잔존 → 재현성 보강.

### Nits
- **n1.** v0.2 헤더에 "N=7 및 추가 ablation 예정"이라 미완 상태를 노출 — 제출본에서 제거.
- **n2.** §5.4 "M²GRPO ~68% (≈ final)" 추정치를 메인 비교에 섞음 — 정확값으로 교체.
- **n3.** Abstract "state-of-the-art at N=5" 표현은 M1·M3 미해결 상태에서 과장 — 톤 하향.
- **n4.** "Neighbor GRPO"(2511.16955, 이미지생성)와 명칭 충돌 — abstract 첫 문장에서 "spatial neighbor agents in a swarm" 명시.

---

## 이 연구의 방어 가능한 진짜 기여

세 전문가와 내 검증이 만장일치로 수렴하는, **데이터가 실제로 지지하는** 기여는 다음 하나의 묶음이다 (성능 우위 claim은 여기 포함되지 않는다):

1. **Signal Degradation의 발견·수식적 특성화** [substantial에 근접].
   "좋은 정책 → 이웃 보상 std→0 → advantage가 noise → policy drift"는 (a) step-level group-relative 방법 *고유*의 실패 모드, (b) 수식 조건(σ^N(i)→0, λ₃=0)으로 특징지어짐, (c) 경험적 흔적(N=3 best→final 18cm 회귀, N=5 seed1 발산)이 있음. **이것은 사전 가설 H1~H3 어디에도 없던, 연구가 우연히 발견한 진짜 insight다.** 수혜자가 명확하다 — "step-level group-relative RL(GRPO 변종)을 설계하는 연구자"는 이 경고를 얻는다. (단 M5: σ 직접 측정으로 일차 증거화 필요.)

2. **Analytical Gaussian KL의 log-std anchoring 메커니즘** [작지만 재사용 가능].
   "sample-based KL은 logσ에 대해 기댓값 gradient 0이라 anchoring 못 하고, analytical KL의 e^{2δ}−1 항이 restoring force를 준다"(§3.4, A.2)는 Gaussian policy + KL을 쓰는 누구에게나 유용한 처방. **검증 필요**: A.2의 "∂/∂logσ E[logπ]=E[(a−μ)²/σ²−1]≈0" 주장은 수식상 타당해 보이나 코드·실험 재현은 내 범위 밖. 사실이면 단단한 알고리즘 기여.

3. (조건부) **consensus 제어이론과의 framing 연결** — 동치 자체는 사소하나, "GRPO baseline을 graph Laplacian filtering으로 해석"은 GRPO-GCC와의 차별화 서사로 가치. 단 Theorem이 아닌 Motivation으로.

**핵심: 이 논문의 한 문장 기여는 "NRPO가 더 좋다"가 아니라 "step-level neighbor-relative advantage는 Signal Degradation이라는 고유 실패 모드를 낳으며, analytical KL로 완화된다"이다.** 이 문장은 데이터가 지지하고, 선행에 없으며, 수혜자가 분명하다.

---

## Publishable로 가는 최소 경로 (작업목록·공수·도달 가능 venue)

### 경로 A — "메커니즘/분석 논문"으로 재포지셔닝 (권장, 현실적)

목표: 성능 우위 claim을 버리고 Signal Degradation+KL을 title-level 기여로. **도달 venue: 워크숍(즉시) → RA-L/IROS(보강 후).**

| # | 작업 | 공수 | 효과 |
|---|------|------|------|
| 1 | best/final 기준 통일 + seed 5→8 확장 + std·검정 추가 (M1·M3) | 3~5일(재실행+집계) | 신뢰성 회복. "동등 성능"으로 정직화 |
| 2 | σ^N(i) 직접 로깅·플롯 (M5) | 1~2일(로깅 추가+재실행) | Signal Degradation을 일차 증거화 — 회생의 핵심 |
| 3 | 이웃 ablation: full vs role vs ring + degree 고정 λ₂ (M6) | 3~4일(코드+실험) | NRPO 정체성 검증 |
| 4 | MAPPO 1000k 셀 채우기 (M4) | 0.5일 | 비대칭 예산 제거 |
| 5 | Related Work 보강 + GRPO-GCC 본문 정독 (M7) | 2일 | 선행 미숙지 reject 방어 |
| 6 | Laplacian Theorem→Remark 강등, 기여 재서술 (M2·M8) | 1일(집필) | 과장 제거, 정직성 |
| 7 | λ₃>0 robustness (M9) | 1~2일 | 결론이 reward shaping 인공물 아님 입증 |

**총 공수: 약 2~3주(실험 GPU 시간 별도). 1·2·5·6은 회생의 필수 4종.**
도달 가능: **1·2만으로 워크숍(NeurIPS/ICRA workshop) 제출 가능. 1~7 완료 시 RA-L 또는 IROS 본회의 borderline.**

### 경로 B — "성능 우위 논문" 고수 (비권장)

best/final 통일·MAPPO 1000k·seed 확대 후에도 NRPO가 통계적으로 우위를 유지해야 성립. **현재 §5.4 데이터(final-vs-final NRPO 패배)로 보아 성공 확률 낮음.** 추천하지 않는다.

### 도달 불가 (현재 데이터로)
top-tier(NeurIPS/ICML/CoRL): Signal Degradation+KL이 단단해지고, 표준 벤치마크 2개+N≥7+통계까지 갖춰도 *경계선*. 현재로선 비현실적.

---

## 냉정한 한 줄 평결

**"NRPO가 더 좋다"는 논문으로는 저자 자신의 표(§5.4 final-vs-final 패배)에 의해 이미 죽었다 — 그러나 "step-level neighbor-relative advantage의 Signal Degradation 발견과 analytical KL 처방"이라는 메커니즘 논문으로 무게중심을 옮기고 σ 측정·이웃 ablation·통계를 보강하면, 워크숍에서 시작해 RA-L까지 정직하게 회생할 수 있는 살아있는 연구다.**

---

## 핵심 결론 8~12줄 요약 (오케스트레이터 종합용)

1. **최종 등급: 강한 거절(현재 초안)**. 단일 치명 결함이 메인 표에 내장 — NRPO만 best eval, baseline은 final eval로 보고한 비대칭 비교가 "72.2%>67.8%" 우위를 인공 생성.
2. **내 독자 발견(전문가보다 강함)**: M²GRPO best를 추정할 필요도 없다. 저자 자신의 §5.4 표가 동일기준(final)에서 NRPO 61.6% < M²GRPO 67.8%, 즉 **메인 claim은 저자의 표에 의해 자가 반박**된다. 이것이 단일 최대 결함.
3. **H1(sample efficiency) 완전 기각 확인** — comparison-3way 전 시점(50k/100k/500k/1000k)에서 NRPO가 두 baseline에 패배. 초안은 평가 기준을 best peak로 옮긴 goalpost 이동.
4. **세 전문가 만장일치 6대 약점**(비대칭 비교/H1 기각/통계 부재/Laplacian 과장/기여 재정렬/H2·H3 미실행)을 내 원자료 대조로 전부 확인.
5. **상충점 판정**: Laplacian 동치는 strategist(사소함) 손 — 한 줄 정의 재서술이라 Theorem 자격 없음, Remark로 강등. 단 consensus *framing*은 GRPO-GCC 차별화에 살릴 가치(surveyor 부분 인정).
6. **GRPO-GCC(2510.08607) 선점 위협 실재**하나 advantage 수식 미확정 — 집필 전 본문 정독 필수. Related Work에 GRPO-GCC·STAS·GiGPO 통째 누락은 그 자체로 reject 사유.
7. **유일한 방어 가능 기여**: Signal Degradation 발견 + analytical Gaussian KL(log-std anchoring). 사전 가설 밖에서 나온 진짜 insight, 수혜자(GRPO 변종 설계자) 명확.
8. **회생 경로**: 성능 논문→메커니즘 논문 재포지셔닝. 필수 4종(best/final 통일+seed 확대+통계 / σ 직접 측정 / 이웃 ablation / Related Work 보강), 공수 약 2~3주.
9. **도달 venue**: σ 측정+통계만으로 워크숍 즉시 가능, 전체 보강 시 RA-L/IROS borderline. top-tier는 현 데이터로 비현실적.
10. **내 독자 판단(전문가와 다른 점)**: 종합 점수를 전문가 평균(2.16)보다 낮은 **1.8/5**로 매긴다 — 이유는 메인 claim이 외부 비교가 아니라 *저자 자신의 §5.4 표*로 반박된다는 점이 단순 "약한 비교"보다 신뢰성에 더 치명적이기 때문. 정직성(부정결과 미은폐·재현성)은 진짜 강점이며, 이것이 회생을 가능케 하는 유일한 발판이다.
