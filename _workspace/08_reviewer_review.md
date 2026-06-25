# 08 · 심층 적대적 리뷰 (Critical Review) — NRPO 영어 논문, 제출 직전

> 리뷰어: critical-reviewer (top-tier 학회 리뷰어 관점) · 2026-06-19
> 대상: `docs/paper-en/main.tex` (재포지셔닝 완료본, KAIA 양식)
> 교차 검증 출처: `docs/result_summary.md` (cross-check 7/7), `docs/sd_metrics.md`, `_workspace/00_director_direction.md`
> 스코프: 제출 가능성 판정 + reject 사유 선제 발굴. 직접 수정하지 않고 [심각도|근거|개선안] 제시.

---

## 종합 평가

**한 줄 핵심 판정:** 재포지셔닝은 정직하고 영리하다 — "벤치마크 승리" 사망을 인정하고 "Signal Degradation 규명 + KL 완화"로 전환한 것은 데이터가 허락하는 최선의 정직한 프레임이다. **그러나 이 정직함 자체가 가장 큰 게재 리스크다: 리뷰어는 "흥미로운 음성 결과(negative result)지만, baseline을 못 이기는데 학회 기여로 충분한가?"를 물을 것이고, 본문은 이 질문을 *서술로* 방어할 뿐 *증거로* 막지 못한다.** SD 메커니즘 증거(fig_sd_amp)는 견고하나 단일 best.pt 롤아웃 한 점에 의존하고, KL 완화의 인과는 β 세 점·시드 3개·검정 없음으로 통계적으로 취약하다.

**게재 추천 등급: 약한 거절 (Weak Reject) — 경계선 상단.**
국내 학회(KAIA, workshop급)라면 **경계(Borderline)**로 상향 가능하나, top-tier(AAMAS/CoRL)라면 명확한 Reject. 현재 형태로 **제출은 가능하나 권장하지 않는다** — 아래 Major 3건(특히 M1·M2) 중 최소 2건을 보강하면 경계→약한 채택으로 올라간다.

**강점 3가지**
1. **재포지셔닝의 정직성** — Abstract·Intro·Contributions·Conclusion 전반에서 "does not surpass"를 선제 명시(line 46, 53, 267, 327, 369). 리뷰어의 #1 공격("cherry-pick")을 본문이 먼저 인정·해부했다. 이건 신뢰를 산다.
2. **통제 비교(controlled comparison)** — 세 알고리즘 동일 MLP actor, advantage 정의만 변경(line 248). "원논문이 제공하지 않은 통제"라는 주장은 코드로 뒷받침된다(director 검증). 논문의 가장 단단한 방법론적 자산.
3. **숫자-증거 정합성이 거의 완벽** — 본문 모든 정량 주장이 `result_summary.md`/`sd_metrics.md`와 일치(아래 §정합성 점검에서 단 1건의 경미한 불일치만 발견). 재포지셔닝 과정에서 숫자를 미화하지 않았다.

**핵심 우려 3가지**
1. **기여 강도(C2의 일반성):** SD가 "step-level neighbor-relative advantage 고유"라는 주장이 *이 환경·이 reward·이 z-score 구현*을 넘어 일반화되는지 증거가 없다. "포장된 음성 결과"로 읽힐 위험.
2. **SD 인과 증거의 단일점 의존:** fig_sd_amp 전부가 *하나의* N=5 β=0.1 best.pt 롤아웃에서 나온다. "drift를 유발한다"는 인과 화살표가 상관(correlation)으로만 입증됨.
3. **KAIA 양식·분량:** figure* 3개 + Summary 페이지로 2–8p 상한에 근접/초과 가능성. `fig:concept`가 데이터 그림인지 도식인지 캡션상 모호.

---

## Major Issues (채택을 좌우 — 미해결 시 reject 사유)

### M1. [Major | §Intro line 46–54, §6.2, §Conclusion | "포장된 음성 결과" 공격에 대한 *증거 기반* 방어 부재]
**문제:** 논문의 정직성은 칭찬할 만하나, 리뷰어가 가장 강하게 reject할 논리는 단순하다 — **"NRPO는 episode-level baseline을 못 이긴다(best 동률, last/final 열세, drift 2배). 그러면 이 방법을 왜 쓰는가? SD는 NRPO가 *만들어낸* 문제이고, KL은 그 자해를 절반만 봉합할 뿐이다. 순(net) 기여는 음수 아닌가?"** 본문은 이 논리를 line 46·327에서 *서술로* 막지만("contribution is the mechanism, not surpassing"), 정작 "이 메커니즘 지식이 *다른 방법/연구자에게* 어떤 행동을 바꾸는가"라는 기여의 외부 가치를 제시하지 못한다. SD가 NRPO만의 함정이라면, 그 교훈은 "NRPO/step-level neighbor advantage를 쓰지 말라"로 귀결될 수 있다 — 이건 자기 방법을 죽이는 결론이다.

**개선안:**
1. **SD를 NRPO 너머로 일반화하라.** SD 조건은 "z-score normalizer의 분모가 학습 진행에 따라 0으로 붕괴"다. 이는 *모든 group-relative/GRPO 계열*에서 그룹 내 보상 분산이 수렴하면 발생할 수 있는 일반 현상이다(실제 line 378 Related Work의 PopArt 단락이 이 씨앗을 갖고 있다). "NRPO 고유"가 아니라 "**group-relative RL이 수렴 근처에서 겪는 일반적 normalizer-collapse의, swarm에서 가장 선명하게 드러나는 사례**"로 격상하면, 기여가 "한 알고리즘의 버그 리포트"에서 "GRPO 계열 전반의 설계 원칙"으로 바뀐다. → **Abstract/Contribution 1을 "a failure mode of step-level group-relative advantage estimation, of which NRPO is the cleanest instance"로 재서술.**
2. **"왜 step-level neighbor advantage를 그래도 쓰는가"의 *양성* 증거를 최소 1개 제시.** 현재 line 372(follower1 credit)는 *서술적 직관*일 뿐 측정값이 없다. best 평가 시점에서 NRPO가 episode-level 대비 *어느 측면에서라도* 우위인 단일 지표(예: per-follower 형성 오차 분산이 더 균등, 또는 수렴 *속도*가 특정 구간에서 빠름)를 하나라도 측정해 제시하면 "순 기여 음수" 공격이 막힌다. 없으면 line 372를 "this potential is not realized in our metrics; we leave its empirical confirmation to future work"로 정직하게 강등.

### M2. [Major | §4.4 Empirical Evidence line 224, fig:sd_amp | SD→drift 인과가 단일 best.pt 롤아웃의 *상관*으로만 입증]
**문제:** SD 메커니즘 주장 전체("σ→0 → |A| O(1) 증폭 → noise-driven drift")의 핵심 정량 증거(7.6×, 3.6×, clip 3.0→10.5%)가 `sd_metrics.md` 기준 **N=5 β=0.1 best.pt 단 하나의 체크포인트, 40 롤아웃**에서 나온다. 이는 두 가지 약점:
- **(a) 인과 단절:** fig_sd_amp는 "잘 형성된 step에서 |A|가 O(1)로 유지된다"(증폭의 *존재*)는 보이지만, "그 증폭이 *실제로 drift를 일으킨다*"(증폭→drift)는 보이지 *않는다*. drift는 *학습 중* 발생하는데, 증거는 *수렴된 best.pt의 고정 정책* 롤아웃이다. 즉 **학습 동역학 증거가 아니라 정적 스냅샷**이다. 리뷰어: "증폭이 크다는 건 알겠는데, 그게 gradient를 통해 정책을 움직였다는 직접 증거는?"
- **(b) 단일 시드/단일 N:** β=0.1 한 점만. no-KL(β=0)에서 증폭이 *더 큰지*, N=3/7에서 어떻게 변하는지 미측정 — SD가 "step-level neighbor advantage 고유"라는 주장의 핵심 대조군이 빠졌다.

**개선안:**
1. **학습-시점 증거를 추가하라(director가 A3b로 식별, 미실행).** 로깅 패치로 *학습 중* per-update의 (σ̄, |A|̄ 또는 adv-std, grad-norm) 곡선을 β=0 vs β=0.1로 기록하면 "drift 구간에서 grad-norm이 noise로 치솟고 KL이 그것을 누른다"는 *동역학적* 인과가 그려진다. director 추정 ~3 GPU-h. **이게 M2를 닫는 가장 강한 한 수.** 비용이 막히면 최소한:
2. **증폭 측정을 β=0 best.pt에도 적용**해 "no-KL에서 clip% / 증폭계수가 더 크다"를 보이면, 적어도 KL이 증폭을 누른다는 대조가 생긴다(기존 best.pt 재롤아웃, 재학습 0).
3. **본문 표현 정직화:** line 224·216의 "drives the drift", "produce the drift"를 "is *consistent with* the drift mechanism we hypothesize"로 약화하거나, 위 동역학 증거를 추가해 인과 주장을 유지하라. 현재는 상관을 인과로 진술한다.

### M3. [Major | §5 Setup line 248, tab:n5 footnote, §5.6 | MAPPO "reference ceiling" 분리가 *회피*로 보일 여지 + N-scan confound 인정이 결론을 약화]
**문제(MAPPO):** MAPPO를 50k-step "reference ceiling"으로 분리한 것은 director 디렉티브에 따른 *정당한* 처리다. 그러나 표(tab:n5)에는 여전히 MAPPO가 *같은 표 안*에 best 68.8로 NRPO+KL 72.2 *아래*에 위치한다. 시각적으로 "NRPO가 MAPPO를 이긴다"는 인상을 준다 — 정작 MAPPO는 1/20 예산이다. 리뷰어: "예산 1/20인 MAPPO가 이미 64.2% final인데, 1M까지 돌리면 NRPO를 넘지 않겠는가? 그러면 critic-free라는 전제 자체의 실용적 가치는?" 본문은 이 질문에 line 327·381에서 "make no sample-efficiency claim"으로 *방어*하지만, MAPPO 수렴 상한이 없으니 **"NRPO가 어떤 실용적 우위라도 갖는가"가 미해결로 남는다.** director는 이를 의도적으로 rebuttal 카드로 보류했으나, *제출본*에 노출된 상태에서는 desk-reject 트리거가 될 수 있다.

**문제(N-scan):** line 330은 N-scan이 "agent-count comparison, not clean isolation of neighbor degree"임을 정직하게 인정한다 — 좋다. 그러나 이 인정은 동시에 **H3 결론("larger neighborhood → stability") 자체를 confound에 노출**시킨다. N=5의 3/3가 "이웃 4개" 때문인지 "에이전트 5개·관측 차원·기하 변화" 때문인지 구분 불가하다고 *저자가 스스로 말했으므로*, H3 주장은 "관찰된 상관"이지 검증된 인과가 아니다. 그런데 Abstract(line 29)·Conclusion(line 375)은 H3를 "robustness emerges/persists"로 다소 단정적으로 서술한다.

**개선안:**
1. **MAPPO:** (a) tab:n5에서 MAPPO 행을 표 본체에서 분리(별도 mini-table 또는 회색 음영 + 명시적 "not comparable" 라벨)하여 시각적 순위 인상을 제거. (b) Limitations(line 381)에 이미 "non-budget-matched MAPPO"가 있으나, **"MAPPO를 1M까지 돌리면 NRPO를 넘을 수 있으며, 이 경우에도 본 논문의 기여(SD 메커니즘·KL)는 critic-free 영역 내부에 한정되어 무손상"**이라는 한 문장을 선제 추가해 reviewer의 질문을 먼저 인정. (c) 여유가 되면 director D2(MAPPO 1M, 3 seeds) 실행이 가장 깨끗 — 단 critic-free 메시지엔 불필요하므로 우선순위는 M1/M2 아래.
2. **N-scan:** Abstract·Conclusion의 H3 서술을 "the 2/3→3/3 transition *co-occurs with* N=5 under the complete graph (confounded with agent count/obs-dim/geometry)"로 한정. **현재 line 330의 정직한 confound 인정과 Abstract/Conclusion의 단정 서술 사이의 톤 불일치**를 맞춰라. H3를 "supported with an important qualification"(line 374)으로 이미 본문에선 한정했으니, Abstract만 정렬하면 된다.

---

## Minor Issues (개선 권장)

### m1. [Minor | §Abstract line 29 vs tab:n5 | no-KL best 수치 표기 불일치 (경미)]
**근거:** Abstract line 29와 Intro line 46은 no-KL best를 "44.9"로, drift를 "20.0"으로 쓴다 — `result_summary.md` line 27(44.9±9.5, drift 20.0)과 일치. **단, line 51(Contribution 2)도 "44.9 to 72.2"로 일치.** 교차검증 결과 **수치 불일치는 사실상 없음** — 이 항목은 "이상 없음" 확인용으로 남긴다. (유일하게 확인 필요했던 지점: Abstract line 29의 "44.9"가 tab:n5의 no-KL best 44.9와 일치함을 확인.) → **조치 불요.**

### m2. [Minor | §4.2 line 212–216, Appendix | noise model 식의 엄밀성]
**근거:** line 214의 advantage = (η^i − η̄)/(std(η)+ε)는 "z-score of pure noise, magnitude O(1), sign random"이라 진술한다. 이 진술의 핵심(부호 무작위 → random walk → drift)이 본문에서 *말로만* 전개되고, "왜 random-sign O(1) gradient가 *체계적* drift(단순 진동이 아니라 좋은 상태에서 *멀어짐*)를 낳는가"의 메커니즘이 빠졌다. 부호가 무작위면 기대 변위는 0인데 왜 *systematic* drift인가? (답: 좋은 상태는 형성 오차 공간의 *경계/최적점*이라 random walk가 한 방향으로만 벗어날 수 있음, 또는 clip 비대칭. 본문엔 없음.)

**개선안:** §4.2에 "random-sign이지만 좋은 정책은 보상 표면의 극점에 있어 무작위 보행이 *편향 없이도* 이탈만 가능(흡수 장벽 없음)"이라는 한 줄, 또는 clip(line 224의 10.5%)이 도입하는 비대칭이 drift에 방향성을 준다는 연결을 추가. 현재는 "noise → drift"의 마지막 논리적 고리가 비어 있다.

### m3. [Minor | §3.2 Laplacian Proposition line 167–175 | "unweighted undirected graph" 가정과 실제 사용 그래프의 정합]
**근거:** Proposition은 unweighted undirected graph에 대해 성립하고 증명도 깨끗하다. numerator 한정(line 175 Corollary)도 정확히 명시됨 — 과장 없음(좋다). 단, 실험은 *complete graph*(line 122, d_i=N−1)를 쓴다. complete graph에서 L_rw의 Fiedler value·consensus 속성은 자명(모두 연결)하므로, "consensus dynamics와 연결"이라는 이론적 의의가 *이 실험 설정에서는* 다소 공허하다(이웃 구조의 비자명성이 0). Conclusion line 381이 "relating Fiedler value to convergence"를 future work로 미루는 것은 정직하나, 그렇다면 **현재 Laplacian 동치는 "이론적 뼈대"라기보다 "1줄 대수 관찰"**이라는 비판이 가능.

**개선안:** Laplacian 동치의 *현재* 기여를 과대평가하지 말 것. line 52 Contribution 3의 "theoretical backbone that links... and explains why σ→0 coincides with formation consensus"에서 "explains why"는 강하다 — complete graph에선 σ→0이 *기하적* 수렴의 직접 결과이지 Laplacian 구조 덕이 아니다. "provides a graph-theoretic *interpretation* of the numerator, suggesting (future) sparse-graph extensions where the Fiedler value governs convergence"로 톤 조정.

### m4. [Minor | §5.3 KL Ablation line 305, tab:kl | β 2점만으로 "critical coefficient" 주장]
**근거:** line 305는 "non-monotonic behavior across β shows the difficulty is a critical coefficient, not the KL mechanism itself"라 결론한다. 그러나 측정된 β는 {0, 0.01, 0.1} 3점뿐이고, 0.01에서 *오히려 더 나쁨*(drift 60.5)은 "critical coefficient"보다 "0.01은 ref-update 주기(K=50)와의 상호작용으로 불안정"일 수도 있다. 단일 시드(seed 1) 발산이 평균을 지배(result_summary line 47: seed1 final −108.4)하므로, "non-monotonic"이 *robust*한 현상인지 *한 시드의 사고*인지 불명.

**개선안:** (a) β=0.05, 0.2를 추가하면 "U자형 critical coefficient"가 견고해진다(재학습 필요, rebuttal 카드). (b) 비용이 막히면 본문에서 "0.01의 악화는 seed 1 divergence가 지배하며(다른 두 시드는 안정), 따라서 mean drift 60.5는 단일-시드 사고에 민감하다"고 명시 — 현재 line 305·319는 이 시드 민감성을 표 밖으로 숨긴다.

### m5. [Minor | §5.4 Learning Dynamics line 324 | entropy Δ 수치의 출처 불명]
**근거:** line 324의 entropy 감소량(episode-level Δ=1.10, no-KL 0.08, KL=0.1 Δ=0.28, N=3 worst Δ>2)은 `result_summary.md`·`sd_metrics.md` 어디에도 없다. CLAUDE.md에는 "Δ=0.3"(KL), "Δ=0.08"(no-KL)이라는 *다른* 값이 있다(본문 0.28과 근사하나 1.10·>2는 출처 미확인). **재집계 footing(7/7 cross-check)에 포함되지 않은 숫자**라 검증 불가.

**개선안:** entropy Δ 수치를 `aggregate_results.py`/`result_summary.md`에 편입해 cross-check 대상에 넣거나, 출처(어느 run/seed의 어느 로그 채널)를 캡션/각주에 명기. 현 상태로는 "본문에만 존재하는 숫자"라 리뷰어가 재현성 의심.

### m6. [Minor | §5.6 / fig:nsize line 352 | "drift gap widens to 28 points at N=7" 출처]
**근거:** fig:nsize 캡션(line 352)은 N=7 drift gap을 "28 points"로 쓰고, line 330 본문은 "final reduction falls to 38.8% from ~61%"라 한다. `result_summary.md` line 31: N=7 best 66.6, final 38.8 → drift gap = 27.9pp ≈ 28. 정합 OK. 단 본문(line 330)은 best-final을 "~61→38.8"로 *N=5 대비*로 쓰고 캡션은 *N=7 절대 gap*으로 써서 독자가 28이 어디서 왔는지 혼동 가능.

**개선안:** 본문과 캡션 모두 "N=7 best 66.6 − final 38.8 = 27.9pp drift"로 통일 표기.

### m7. [Minor | §5.1 Setup | 통계 검정 부재가 Limitations엔 있으나 본문 주장엔 미반영]
**근거:** line 267은 "72.2 versus 73.0 percent... statistically indistinguishable"이라 *검정 없이* "statistically"를 쓴다. 3 seed·CI 없음 상태에서 "statistically indistinguishable"은 부적절한 통계 용어 사용 — 실제로 검정을 안 했으면 "within seed variance" 또는 "within the ±6.1/±11.4 std overlap"이 정확.

**개선안:** line 267·369의 "statistically indistinguishable"을 "within the (overlapping) seed standard deviations (72.2±6.1 vs 73.0±11.4)"로 교체. 검정 안 한 채 "statistically"를 쓰면 그 자체가 reject 사유가 될 수 있다.

---

## Nits (표현·표기)

- **n1.** [§Abstract line 29] 한 문장이 6줄(여러 절 중첩) — "...and prove that its advantage numerator is mathematically equivalent..." 문장을 2개로 분할 권장. 가독성.
- **n2.** [§2 fig:concept line 119 / line 39] `fig:concept`는 TikZ 도식(데이터 그림 아님)인데, CLAUDE.md는 이걸 "placeholder"로 표기. 실제 .tex엔 완성된 TikZ가 있음 → CLAUDE.md 상태와 .tex 실제가 불일치(문서 위생). 제출엔 영향 없음.
- **n3.** [§4.3 line 180] PPO-clip 손실 부호 통일은 잘 됨(minimize negative). 단 line 178 "i.e. the negative of the standard PPO objective"는 자명 — 생략 가능(분량 절약).
- **n4.** [tab:n5 line 295] "NRPO+KL .01" 행의 Final −15.7, Drift 60.5 — `result_summary.md`와 일치. 단 음수 reduction을 표에 굵게/일반 혼용 없이 일관 표기 확인.
- **n5.** [§Related Work line 378] 19편 인용은 KAIA workshop 기준 충실(B10 작업 반영). DGN 인용 저자명 "Dun, Chen" — 원논문은 Jiang/Lu 중심, "Dun, Chen"은 오기 가능성(검증 권장, references.bib line 99).
- **n6.** [전체] "competitive with / on par with" 표현이 일관되게 사용됨 — "surpass/outperform/beat" 0건 확인(director DROP 디렉티브 준수 검증 완료). "robust/robustly"는 line 235·267·330·344에 남아있으나 모두 "passing robustness" 맥락으로 한정돼 과장 아님. "proves/guarantee"는 Proposition(line 167) 외 부적절 사용 없음 — Laplacian "prove"는 1줄 대수라 정당.

---

## 임팩트 Top 개선 아이디어 (게재 좌우, 우선순위순)

### Top 1 — SD를 "NRPO 고유 버그"에서 "GRPO 계열 일반 원칙"으로 격상 (M1)
**무엇:** Signal Degradation을 "step-level neighbor advantage 고유 실패모드"가 아니라 "**group-relative normalizer가 그룹 보상 분산 수렴 시 겪는 일반 현상, swarm formation이 그 가장 선명한 발현**"으로 재서술. Related Work의 PopArt 단락(line 378)을 이 일반화의 앵커로 끌어올림.
**왜 중요:** 기여가 "한 알고리즘 버그 리포트(국소·낮은 임팩트)"에서 "GRPO 설계 원칙(광범위·인용 가능)"으로 바뀐다. M1의 "포장된 음성 결과" 공격을 정면 무력화 — 음성 결과가 아니라 *전이 가능한 설계 교훈*이 된다. **재학습 0, 집필만.** 가장 비용 대비 임팩트 큰 한 수.

### Top 2 — SD→drift 인과를 학습-시점 곡선으로 증명 (M2)
**무엇:** β=0 vs β=0.1 학습 중 (σ̄, adv-std, grad-norm) 곡선 로깅(director A3b, ~3 GPU-h). drift 구간에서 grad-norm이 noise로 치솟고 KL이 누르는 *동역학*을 figure로.
**왜 중요:** 현재 SD 인과 증거는 정적 best.pt 스냅샷 상관뿐. 학습-시점 곡선은 "증폭→drift" 화살표를 직접 그린다 — 논문의 *1차 기여*를 상관에서 인과로 승격. 막히면 차선: β=0 best.pt에도 증폭 측정 적용(재학습 0).

### Top 3 — MAPPO 시각적 순위 인상 제거 + N-scan confound를 Abstract까지 정렬 (M3)
**무엇:** tab:n5에서 MAPPO 행 시각 분리("not comparable" 명시) + Abstract의 H3 서술을 본문(line 330·374)의 confound 인정 수준으로 하향.
**왜 중요:** desk-reject 트리거 2개(unfair baseline 인상, confounded 단정)를 *제출 전에* 봉합. 재학습 0, 집필만.

### Top 4 — KL ablation의 시드 민감성 정직화 (m4)
**무엇:** β=0.01 악화가 seed 1 단일 발산에 지배됨을 본문에 명시; 가능하면 β={0.05, 0.2} 추가로 U자형 견고화(rebuttal 카드).
**왜 중요:** 2차 기여(C3 KL)의 핵심 증거가 "critical coefficient"인데, 현재 mean이 단일 시드 사고에 취약. 정직화만 해도 신뢰↑.

### Top 5 — "양성 측면" 단일 지표 확보 (M1 보조)
**무엇:** NRPO가 episode-level 대비 *어느 측면에서라도* 우위인 측정값 1개(per-follower 오차 균등성, 또는 구간별 수렴 속도). 없으면 line 372를 future work로 정직 강등.
**왜 중요:** "순 기여 음수" 공격을 막는 최소한의 양성 증거. 기존 롤아웃 재분석으로 저비용 시도 가능.

---

## 다음 개정 라운드 우선순위

| 순위 | 항목 | 비용 | 담당 | 게재 영향 |
|------|------|------|------|----------|
| **1** | **M1: SD 일반화 재서술** (Top 1) | 낮음(집필) | academic-writer | **최고** — 기여 등급 자체를 올림 |
| **2** | **M3: MAPPO 시각분리 + N-scan Abstract 정렬** (Top 3) | 낮음(집필) | academic-writer | 높음 — desk-reject 트리거 제거 |
| **3** | **m7·m4·m2: 통계용어 정직화 + KL 시드민감성 + noise model 마지막 고리** | 낮음(집필) | academic-writer | 중상 — 통계/논리 빈틈 봉합 |
| **4** | **M2: 학습-시점 SD 곡선** (Top 2) | 중(~3 GPU-h) | experiment-engineer | 높음 — 1차 기여 인과 승격. *집필 라운드와 병렬, 막히면 best.pt 재롤아웃으로 대체* |
| **5** | m5: entropy Δ 출처 편입 / m6 표기통일 / n5 인용 검증 | 낮음 | experiment-architect + writer | 중 — 재현성 위생 |
| 보류(rebuttal 카드) | MAPPO 1M, β 추가점, seed 5→10+검정 | 중 | experiment-engineer | — desk-reject 임박처(AAMAS) 노릴 때만 |

**제출 판정:** 순위 1·2·3(전부 집필, 재학습 0, 1일 내 가능)을 반영하면 **경계→약한 채택**으로 올라가 국내 학회(KAIA) 제출 가능 수준. 순위 4(M2 동역학 증거)까지 닫으면 top-tier workshop도 방어 가능. **현재 그대로는 제출 비권장(Weak Reject 리스크).**

---

## 정합성 점검 요약 (숫자 교차 검증 — 본문 ↔ result_summary.md / sd_metrics.md)

| 본문 수치 | 위치 | 출처 대조 | 판정 |
|-----------|------|-----------|------|
| 72.2 / 73.0 / 67.8 / 61.6 (best/M2best/M2final/NRPOfinal) | Abstract·tab:n5 | result_summary line 26·29 | ✅ 일치 |
| drift 10.7 / 5.2 / 4.6 | Abstract·tab:n5 | result_summary line 25·26·29 | ✅ 일치 |
| no-KL best 44.9, drift 20.0 | line 46·tab:n5·tab:kl | result_summary line 27 | ✅ 일치 |
| KL=.01 final −15.7, drift 60.5 | tab:n5·tab:kl | result_summary line 28 | ✅ 일치 |
| 7.6× / |A|1.3–1.4 / 3.6×(4.7→16.9) / clip 3.0→10.5% | line 224·fig:sd_amp | sd_metrics.md 전부 | ✅ 일치 |
| N=3/5/7 best 60.1/72.2/66.6, min 46.8/63.8/58.9 | tab:nsize | result_summary line 30·29·31 | ✅ 일치 |
| N=3 per-seed 58.7/46.8/74.8 | tab:n3 | result_summary line 52–54 | ✅ 일치 |
| N=7 per-seed 76.6/58.9/64.4 | line 330 | result_summary line 55–57 | ✅ 일치 |
| seed1 발산 0.513→1.867m (no-KL) | line 222 | CLAUDE.md phase-4 log (1.867 확인) | ✅ 일치 (단 result_summary엔 미수록 — 로그 출처) |
| N=7 final 38.8% / drift ~28 | line 330·352 | result_summary line 31 (38.8, drift 27.9) | ✅ 일치 |
| **entropy Δ 1.10 / 0.08 / 0.28 / >2** | **line 324** | **result_summary·sd_metrics 부재** | **⚠️ 출처 미확인 (m5)** |

**결론:** 정량 정합성은 *거의 완벽* — 재포지셔닝 과정에서 숫자 미화 없음. **단 1건(entropy Δ, m5)만 cross-check footing 밖**. 주장↔증거 충돌은 발견되지 않음.
