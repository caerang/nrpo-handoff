# 00 · 연구 방향 검토 (PI Direction Review)

> 작성: research-director (PI) · 2026-06-16 (1차) → **갱신 2026-06-18 (2차, 부분 재실행)**
> 스코프: 단독 방향 검토(standalone) + A2-1 재집계 반영.
> 1차 증거: `CLAUDE.md`, `docs/research-proposal.md`, `docs/paper-en/main.tex`, `docs/qna-m2grpo-mappo-impl-critique.md`,
> `results/{mappo,m2grpo,nrpo}/*/experiment_results.json`, `src/algorithms/nrpo.py`, `docs/phase-4-experiments-log.md`.
> **2차 신규 증거: `docs/result_summary.md` (A2-1, footing 통일 재집계, cross-check 7/7 일치), `scripts/aggregate_results.py`.**

---

## ⚠️ 2차 갱신 헤드라인 (2026-06-18) — C4 붕괴, 메커니즘 논문으로 전환

**1차 리포트의 D1(footing 통일)이 실행됐고, 내가 R1/R2로 경고한 worst-case가 현실이 됐다.**
footing을 통일하니 **NRPO+KL은 어떤 동일 기준으로도 M²GRPO를 이기지 못한다**:

| 지표(동일 footing) | M²GRPO | NRPO+KL=.1 | 판정 |
|---|---|---|---|
| Best red. | **73.0±11.4** | 72.2±6.1 | 사실상 동률, M²GRPO 약간 위 (NRPO 분산 작음) |
| Last-win red. | **68.6** | 61.3 | M²GRPO 명확히 위 |
| Final red. | **67.8** | 61.6 | M²GRPO 명확히 위 |
| Drift gap(pp) | 5.2 | **10.7** | **NRPO가 더 불안정** |

→ 기존 "NRPO 72.2 > M²GRPO 67.8"은 **NRPO=best vs M²GRPO=final이라는 cherry-picked footing의 산물**이었음이 코드로 확정.
**C4(벤치마크 승리)는 "약함"이 아니라 "성립 불가(사망)"로 강등.** "surpassing M²GRPO" 프레임은 폐기한다.

**그러나 critic-free 내부 비교에서 KL 효과는 견고**(재집계로 오히려 강화):
no-KL best 44.9 / drift 20.0pp → KL=.01 best 44.8 / drift **60.5pp**(seed1 발산) → **KL=.1 best 72.2 / drift 10.7pp.**
즉 *β=0.1이 critic-free group-relative RL의 drift를 ~2배(20→10.7pp) 줄이고 best를 44.9→72.2로 끌어올린다*는 주장은 동일 footing에서 살아있다.

**판정: 이 논문은 "벤치마크 승리" 논문이 아니라 처음부터 "메커니즘 규명(Signal Degradation) + critic-free drift를 KL로 완화" 논문이었어야 한다. 그 전환(Plan B)이 가장 정직하고 강한 지점이며, go/no-go는 여전히 Conditional-Go(재포지셔닝 집필 후 투고).**

(아래 1차 본문은 보존하되, 변동분은 각 절 말미 `▶ 2차 갱신`으로 표시.)

---

## 현 위치 진단 (검증된 것 / 빈 것 / 정합성)

### 생애주기 위치
주제·갭·가설·실험설계·구현·결과·집필까지 **모두 1회전 완료**. 논문 본문(EN/KO)·데이터 그림 3종 완비, `fig:concept` 도식만 placeholder.
지금은 **"투고냐, 공정성 보강 후 투고냐"의 결정 지점** — 새 발견을 더 캐는 단계가 아니라 *비교 신뢰성을 굳히는* 단계다.

### 검증된 것 (증거로 확인)
- **통제 비교(controlled comparison)는 실재한다.** `nrpo.py:86` advantage = `(r - nbr_mean)/(nbr_std+eps)`, 이웃 축(axis=-1). M²GRPO는 환경 축(axis=0). **세 알고리즘 모두 동일 MLP `SharedActor`, critic-free 통일**(MAPPO만 critic). → 네트워크 교란 없이 "어드밴티지 정의만" 바꾼 비교라는 주장은 코드로 뒷받침된다. 이게 이 논문의 가장 단단한 자산이다.
- **NRPO+KL=0.1 @ N=5: 3/3 PASS, best-eval 평균 72.2%** (`2026-05-27_17-40-22`: 77.8/75.1/63.8) — JSON으로 재확인. ✅
- **Signal Degradation은 실재 메커니즘**이다. `phase-4-log`: KL=0 seed1 ep450–550 발산(→1.867m), KL=0.1에서 발산 0회. σ→0 → advantage noise → drift 라는 인과가 로그로 추적됨. 부정 결과를 *메커니즘 기여*로 전환한 것은 이 논문 최고의 앵글.
- **분석적 KL의 차별점이 실제 코드**다(`nrpo.py:131–148`, 주기적 ref 갱신 + log-std 복원력 `e^{2δ}-1`). Appendix의 "sample-based KL은 log_std에 무력" 논증은 구현·수식 모두 일치.
- **H3 안정성 곡선**: N=3(2/3) → N=5(3/3) → N=7(3/3), best는 N=5에서 포화. JSON 재확인(N=7 `2026-06-15`: 76.6/58.9/64.4). 논문이 "통과 견실성은 성립, 단조 성능은 불성립"으로 *정직하게* 한정한 것은 강점.

### 빈 것 / 약한 고리 (가장 중요)
1. **🔴 MAPPO 수렴 상한 부재 + 평가 footing 불일치.** `train_mappo.py` 기본 `n_episodes=500` → MAPPO는 1 update/ep = **50k env-step에서만** 측정됐다(JSON init_fe ≈0.84로 N=5 run 확인). 그런데 논문 `tab:n5`는 MAPPO 64.2%(3/3)를 **1,000k-step M²GRPO·NRPO와 같은 표에 나란히** 올린다. setup 텍스트에 "MAPPO 50k"라고 각주는 있으나, 표의 시각적 메시지는 "NRPO 72.2 > M²GRPO 67.8 > MAPPO 64.2"다. **리뷰어가 가장 먼저 찌를 곳**: "MAPPO를 1,000k까지 돌리면?" 답이 없다.
2. **🔴 평가 기준 비대칭(NRPO=best, baseline=final).** `tab:hp` 각주가 "NRPO는 best eval, MAPPO/M²GRPO는 final eval"이라고 명시한다. 즉 **승자 선정 지표가 알고리즘마다 다르다.** NRPO best 72.2 vs M²GRPO final 67.8은 동일 축 비교가 아니다. 같은 NRPO run의 final 평균은 ~61%(reduction_final 69.1/68.4/47.2). M²GRPO를 best-eval로 잡으면 거꾸로 뒤집힐 수 있다. **이건 D-1보다 더 치명적인 cherry-pick 외관.**
3. **🟡 업데이트 빈도 비대칭.** 같은 env-step에서 MAPPO 10× 더 자주 업데이트(MAPPO 100 transition/update vs M²GRPO 1000/update). "MAPPO가 50k에서 빠르다"가 critic 덕인지 빈도 덕인지 미분리. 단, 이건 *MAPPO를 약화*시키는 방향이라 NRPO 주장엔 덜 위협적 — 우선순위 낮음.
4. **🟡 통계력 약함.** seeds 3개, 신뢰구간·검정 없음. 72.2 vs 67.8(4.4%p)는 n=3에서 유의성 주장 불가. 논문은 다행히 "유의하게 앞선다"고 과장하진 않음.
5. **🟡 H1·H2 미완.** H1(샘플 효율 우위)은 *기각에 가깝다*(NRPO는 50k에서 ~10%, 1000k 후반에야 따라잡음 — 효율이 아니라 *최종 best* 우위). H2(step vs episode, T sweep)는 **실험 자체가 없음**. 논문은 H1을 조용히 "best-eval 우위"로 재프레이밍했고 H2는 등장하지 않음. 정합성 측면에서 proposal과 paper 간 *가설 drift*가 있으나, paper 쪽이 데이터에 더 정직하다.

### 정합성 판정
결과가 가설을 뒤집은 곳(H1 효율)은 paper가 주장을 **약화·재프레이밍**하여 흡수했다(미화 아님, 오히려 정직). 핵심 정합성 결함은 가설이 아니라 **비교 footing 두 개**(MAPPO 50k, best vs final)다. 이 둘은 *결과를 바꾸진 않지만 신뢰도를 깎는다.*

---

## 기여 감사 (기여별 증거·견고함)

| # | 주장하는 기여 | 뒷받침 증거 | 견고함 | 판정 |
|---|--------------|-----------|--------|------|
| C1 | **NRPO 알고리즘 + Graph Laplacian 동치 증명** | `nrpo.py:86` 구현 = 수식, `nrpo-laplacian-proof.md`, paper Prop+Proof | 증명은 1줄 대수로 자명·견고. 단 "novelty가 증명 자체냐"는 약함(아래 N-positioning) | **견고 (논문급)** |
| C2 | **Signal Degradation: 발견·수식화·실증** | KL=0 seed1 발산 로그, σ↔error 붕괴 그림(fig_sd), tab:sd | NRPO 고유 실패모드를 메커니즘까지 규명. **이 논문의 진짜 새 주장.** | **가장 견고. 핵심 기여.** |
| C3 | **분석적 Gaussian KL (log-std/mean anchoring)** | `nrpo.py` ref 갱신, Appendix 증명, KL ablation 0/0.01/0.1 | β=0.1 임계 효과 명확(46→75%). "sample-KL 무력" 논증 탄탄. | **견고** |
| C4 | **벤치마크: NRPO 72.2 > M²GRPO 67.8 > MAPPO 64.2** | tab:n5 | **가장 약함.** best-vs-final 비대칭 + MAPPO 50k. 4.4%p, n=3, 무검정 | **약함 — 가장 약한 고리** |

**핵심 판단:** 이 논문의 기여는 **C2(Signal Degradation)와 C3(분석적 KL)에 실려 있다.** 이 둘은 vanilla GRPO swap이 *아니라* "step-level neighbor advantage가 enable한 새 실패모드 + 그 해결"이라는 검증 가능한 새 주장이다. 반대로 **C4(순위표)는 가장 흔들리는 다리**이고, 리뷰어의 reject 화력은 전부 여기로 온다. → 다음 수의 1순위는 자명하게 **C4 보강**이다.

> ▶ **2차 갱신 (2026-06-18) — 기여 감사 재판정:**
>
> | # | 기여 | 1차 판정 | **2차 판정 (footing 통일 후)** |
> |---|------|---------|------|
> | C1 | Laplacian 동치 | 견고 | **유지(견고).** 메커니즘 논문에서는 더 중심적 — "왜 σ→0이 동역학적으로 합의 수렴과 같은가"의 이론적 뼈대. |
> | C2 | **Signal Degradation 규명** | 가장 견고·핵심 | **유지·격상. 이제 논문의 1차 기여(main claim).** footing 통일이 오히려 이걸 강화: NRPO drift 10.7pp가 baseline(4.6/5.2)보다 크다는 건 SD가 NRPO 고유 실패모드임을 *정량적으로* 입증. |
> | C3 | 분석적 KL | 견고 | **유지·격상. 2차 기여.** 재집계로 KL ladder가 더 깨끗해짐(44.9/20pp → 44.8/60.5pp 발산 → 72.2/10.7pp). "KL이 critic-free RL의 drift를 완화"는 동일 footing에서 살아남은 유일한 정량 우위. |
> | C4 | **NRPO > M²GRPO 벤치마크 승리** | 약함 | **🔴 사망.** 동일 footing 어디서도 성립 안 함. **삭제하고 "critic-free 영역에서 M²GRPO와 동급(on par)"으로만 보고.** 승리 주장 일체 제거. |
>
> **재포지셔닝된 main message:** "우리는 GRPO를 능가하지 않는다. 우리는 *step-level neighbor advantage가 만드는 새 실패모드(Signal Degradation)를 규명하고, 분석적 KL anchoring으로 그것을 완화하여 critic-free 영역에서 경쟁력 있는(competitive, on-par) 성능을 회복한다*." — 이게 데이터가 허락하는 가장 강한 정직한 주장.

---

## 다음 수 우선순위

| # | 후보 | 임팩트(기여↑) | 비용 | 위험 | 판정 |
|---|------|--------------|------|------|------|
| 1 | **best→final 평가 footing 통일** (M²GRPO·MAPPO도 best-eval 추가 보고, 또는 NRPO도 final로 양쪽 보고) | **높음** — C4의 cherry-pick 외관 제거. *재실행 불요, 기존 로그 재집계 가능* | **매우 낮음**(기존 체크포인트/로그에서 재집계) | 낮음. 단 NRPO final이 M²GRPO에 밀릴 수 있음 → 그래도 "best-eval 우위 + 메커니즘"으로 프레이밍하면 무방 | **진행 (최우선)** |
| 2 | **MAPPO 1,000k 수렴 상한** (`--n_episodes 10000` 또는 10×, 3 seeds, N=5) | **높음** — D-1 봉합, "동일 예산 최종 비교" 성립 | 중(학습 3 seed, GPU 여유 있음) | 중 — MAPPO가 1000k에서 NRPO를 **넘을 수 있다**. 그러면 C4 순위 붕괴. *하지만 그 경우에도 C2/C3는 생존* | **진행 (2순위)** |
| 3 | 추가 seed(→5~10) + 신뢰구간/검정 | 중 — C4 신뢰도↑ | 중(재실행 다수) | 낮음 | **보류**(1·2 후, 여유 시) |
| 4 | {MLP,Mamba}×{episode,step-neighbor} 교차격자 | 중상(원논문 confound 해소 — 강한 앵글) | **매우 높음**(Mamba 구현+4셀×N×seeds) | 높음 — 통제 변수 2개, 새 불안정 유입 | **보류 → Plan C(차기 논문)** |
| 5 | 정책망 Mamba2/3 swap ablation | **낮음(단독)** | 높음 | 높음 | **중단(단독으로는)** — 아래 novelty 판정 |
| 6 | 업데이트 빈도 통제(MAPPO도 G개 모아 update) | 낮음(NRPO 주장 비위협) | 중 | 낮음 | **보류** |
| 7 | H2: T∈{50,100,200} step vs episode | 중 — proposal 약속, step-level 정당화 직접 검증 | 중 | 중 | **보류**(rebuttal 카드로 비축) |
| 8 | **현재 데이터로 즉시 투고** | — | 0 | **높음** — footing 결함 2개 노출 상태 | **조건부(1 보강 후)** |

> ▶ **2차 갱신 (2026-06-18) — 우선순위 재배열 (footing 통일 실행 후):**
>
> | # | 후보 | 임팩트 | 비용 | 위험 | **2차 판정** |
> |---|------|--------|------|------|------|
> | **A2-2** | **재포지셔닝 집필** (C4 삭제, C2/C3 main으로 무게 이동, "on par" 프레임, drift gap 전면화) | **최고** — 논문 생존이 여기 달림 | 낮음(집필) | 낮음 | **진행 (최우선·즉시).** 데이터는 다 있다. 지금 필요한 건 *메시지 재정렬*이지 새 실험이 아니다. |
> | A1 | MAPPO 1M 수렴 상한 | **중→낮음으로 강등** | 중(학습) | — | **보류.** *논리 변화:* C4가 죽었으니 MAPPO는 더 이상 "이겨야 할 경쟁자"가 아니다. MAPPO는 "critic ceiling(참조 상한선)"으로만 위치 → 1M까지 안 돌려도 메시지 무손상. rebuttal 카드로 강등. |
> | A3 | 보조지표(collision rate, consensus time, σ-trajectory) | **중→중상으로 격상** | 낮~중 | 낮 | **조건부 진행 (A2-2와 병렬 가능).** SD가 main claim이 됐으므로 *메커니즘을 더 두껍게* 하는 지표(σ 붕괴 시점 vs error 붕괴 시점의 lead-lag)는 직접 기여를 키운다. 단 fig_sd로 이미 일부 커버 → "있으면 강화, 없어도 투고 가능" 수준. |
> | A4 | KL ablation(0/.01/.1) 정리·강화 | **격상 — 이제 2차 기여의 핵심 증거** | **0(이미 재집계 완료)** | 낮 | **진행 — A2-2에 흡수.** result_summary의 KL ladder를 본문 표로 승격. 추가 실험 불요. |
> | seed 확장(→5~10)+검정 | C2/C3 신뢰도↑ | 중 | 낮 | **보류(rebuttal 카드).** 단 desk-reject 위험처(AAMAS) 노릴 땐 우선순위↑. |

### Novelty 델타 판정 — Mamba (후보 5)
- **변경 내용:** 정책 backbone MLP → Mamba2/3.
- **동반된 새 검증 주장:** 단독 swap → **없음**. NRPO의 어드밴티지 정의·Signal Degradation·KL 어느 것도 backbone에 의존하지 않는다.
- **기여 등급: 없음(incremental).** 게다가 *통제를 흐린다* — 현재 논문의 최대 강점이 "네트워크 고정, advantage만 변경"인데, Mamba를 넣는 순간 그 통제가 깨진다.
- **더 강한 앵글:** Mamba가 의미를 가지려면 후보 4의 **{backbone}×{advantage} 교차격자**로, "M²GRPO 원논문이 못 푼 *backbone-advantage confound*를 해소"하는 **별도 논문(Plan C)**이어야 한다. 현 논문엔 절대 섞지 말 것.

---

## 디렉티브 + go/no-go

### 프로젝트 수준 판정: **Conditional-Go**
핵심 기여(C2 Signal Degradation, C3 분석적 KL, C1 Laplacian 동치)는 재현됐고 통제가 유지되어 **논문 가치가 있다.** 그러나 *공개 비교표(C4)의 footing 결함 2개*가 현재 상태로 노출돼 있어, **그대로 투고하면 "unfair baseline / cherry-picked metric"으로 reject 사유를 자초한다.** 따라서 "지금 투고(Go)"가 아니라 **"우선순위 1 보강 후 투고(Conditional)"**.

### 디렉티브 (누가 / 무엇을 / 왜 / 성공기준)

**D1 — experiment-architect (최우선, 재실행 불요):**
- 무엇: M²GRPO·MAPPO의 **best-eval reduction을 기존 로그/체크포인트에서 재집계**하여 `tab:n5`를 *동일 평가 기준*으로 다시 작성. NRPO는 best와 final 둘 다 병기.
- 왜: C4의 "NRPO만 best, baseline은 final" 비대칭이 가장 빠른 reject 트리거. 재학습 없이 신뢰도를 즉시 복구.
- 성공기준: 모든 알고리즘이 동일 축(최소한 final, 가능하면 best+final 둘 다)에서 비교된 표. NRPO가 final에서 밀리면, 본문 주장을 "best-eval 우위 + post-convergence drift는 한계로 명시"로 정렬.

**D2 — experiment-engineer (2순위, 학습 필요):**
- 무엇: MAPPO N=5, 3 seeds, **1,000k env-step**(≈`--n_episodes 10000`)까지 학습. 50k·1,000k 두 지점 모두 기록.
- 왜: D-1(수렴 상한 부재) 봉합. "동일 예산 최종 성능" 비교가 성립해야 C4가 방어 가능.
- 성공기준: MAPPO@1000k best/final 확보. **결과가 NRPO를 넘더라도 정직하게 보고** — 그 경우 논문 메시지를 "critic-free 영역에서 NRPO가 최선 + Signal Degradation 규명"으로 축소(C4를 critic-free 내부 비교로 한정).

**D3 — academic-writer (D1·D2 결과 반영):**
- 무엇: `tab:n5`·Abstract·Conclusion에서 "surpassing MAPPO"류 문장을 footing 통일 결과에 맞춰 정렬. C2/C3를 *주 기여*로, C4를 *보조 증거*로 무게 재배분.
- 왜: 논문의 생존 기여는 C4 순위가 아니라 C2·C3. 메시지 무게중심을 거기로 옮기면 D2가 나쁘게 나와도 논문이 무너지지 않는다.

**비축(투고 전 불요, rebuttal 카드):** H2 T-sweep, 추가 seed+검정 — 리뷰어가 요구하면 즉시 실행.

---

## ▶ 2차 갱신 (2026-06-18) — 재포지셔닝 앵글 평가 + 갱신 디렉티브

### 대안 앵글 비교 ([성립 가능성 | 근거 충분성 | 리스크])

| 앵글 | 핵심 주장 | 성립 가능성 | 근거 충분성 | 리스크 | 판정 |
|------|----------|:----------:|:----------:|-------|------|
| **B (권고): 메커니즘 + KL drift 완화** | "step-level neighbor advantage가 Signal Degradation을 낳고, 분석적 KL이 critic-free drift를 완화해 GRPO와 *동급* 회복" | **높음** | **충분** — C1/C2/C3 모두 코드·로그·동일-footing 표로 뒷받침. KL ladder가 정량 증거. | 낮음. "능가 아님"을 정직히 말하면 reviewer 신뢰↑ | **채택.** 현 데이터가 허락하는 가장 강한 정직 지점. |
| B′: KL 단독 ("critic-free RL의 drift를 분석적 KL이 잡는다") | M²GRPO/swarm 색을 빼고 일반 critic-free GRPO drift 문제로 | 중 | 부족 — swarm 외 도메인 데이터 없음. 일반화 주장하려면 LLM-GRPO 등 추가 실험 필요 | 높음(scope 과대) | **보류.** B의 한 *주장*으로 흡수하되 논문 전체를 여기 걸지 말 것. |
| C(죽은 앵글): "NRPO가 M²GRPO 능가" | 벤치마크 SOTA | **불가** | 없음(반증됨) | 치명 | **폐기.** |
| D(차기 논문): {backbone}×{advantage} confound 해소 | M²GRPO 원논문이 못 푼 backbone-advantage 교란 분리 | 중 | 현재 0(Mamba 미구현) | 높음·고비용 | **분리(Plan C/차기).** 현 논문 통제 깨므로 절대 혼입 금지. |

**결론:** Plan B가 최선이며 더 강한 대안은 없다(B′는 scope 과대, D는 차기). B는 *기존 데이터만으로 즉시 집필 가능*하다.

### 살릴 / 내릴 / 추가할 주장 (Abstract·기여 문장 수준)

**살린다 (KEEP):**
- C2 Signal Degradation을 **1차 기여**로. *"We identify Signal Degradation — a failure mode unique to step-level neighbor-relative advantages, where σ→0 at consensus turns the advantage into noise and induces post-convergence policy drift."*
- C3 분석적 KL을 **2차 기여**로. *"An analytic Gaussian KL anchor (with log-std restoring force) suppresses this drift, cutting the best-to-final gap from 20.0pp to 10.7pp and recovering 72.2% best-eval reduction."*
- C1 Laplacian 동치를 **이론 뼈대**로(왜 SD가 합의 동역학과 결부되는지).
- drift gap 표(NRPO 10.7 vs M²GRPO 5.2 vs MAPPO 4.6)를 **SD의 정량 증거**로 전면화.

**내린다 / 삭제 (DROP):**
- ❌ "surpassing/outperforming M²GRPO", "best algorithm", "72.2 > 67.8 순위표" 일체. → **"competitive with / on par with M²GRPO in the critic-free regime"**로 교체.
- ❌ Abstract·Conclusion의 "NRPO achieves the highest reduction" 류 → 삭제.
- ❌ MAPPO를 같은 표에서 "이긴" 것처럼 보이는 배치 → MAPPO는 "critic-equipped reference ceiling"으로 명시 분리.

**추가 (ADD):**
- ➕ **정직한 한계 문장**(약점을 기여로 전환): *"NRPO does not surpass episode-level M²GRPO on matched footing; its larger drift is itself the signature of the Signal Degradation we characterize."* — reviewer의 #1 공격을 선제 흡수.
- ➕ KL ladder(0/.01/.1) 본문 표 승격: β=0.01에서 seed1 발산(drift 60.5pp)이 *KL 자체가 아니라 임계 β의 문제*임을 보여 C3를 두껍게.

### 갱신 디렉티브 (1차 D1·D2·D3 대체)

**[GO] D1′ — academic-writer (최우선, 즉시, 신규 실험 0):** `paper-{en,ko}` 전면 재포지셔닝.
- 무엇: 위 KEEP/DROP/ADD대로 Abstract·Contributions·`tab:n5`·Conclusion 수정. `tab:n5`는 `result_summary.md`의 *동일-footing best+final+drift* 표로 교체(NRPO/M²GRPO/MAPPO 모두 동일 축). C4 순위 서사 삭제, C2/C3 main으로 무게 이동.
- 왜: 데이터는 완비. 논문 생존은 메시지 재정렬에 달림. footing 결함은 D1(1차)로 *진단*됐고, 이제 *집필로 봉합*한다.
- 성공기준: "outperform/surpass" 0건, 동일-footing 표 1개, SD가 Abstract 첫 기여로 등장, 정직한-한계 문장 포함.

**[CONDITIONAL] D2′ — experiment-architect (D1′와 병렬, 선택):** A3 보조지표(σ-trajectory lead-lag, consensus time) 재집계.
- 무엇: 기존 best.pt 롤아웃에서 σ 붕괴 step vs error 붕괴 step의 시차를 정량화(재학습 0, 가능하면).
- 왜: SD가 main claim이 됐으므로 메커니즘을 한 겹 더 두껍게. 단 fig_sd가 이미 일부 커버 → *있으면 강화, 없어도 투고 가능*.
- 성공기준: σ가 error보다 먼저 붕괴(lead)함을 보이는 1개 그림/수치. 비용 초과 시 **중단하고 D1′만으로 투고**.

**[HOLD→rebuttal] A1 MAPPO 1M, H2 T-sweep, seed 확장:** 모두 비축. C4가 죽어 MAPPO 상한은 메시지에 불필요 → 학습 자원 투입 보류.

### 다음 단계 단일 선택 (프롬프트 질문 5에 대한 답)
**(1) A2-2 재포지셔닝 집필 진행 = GO.** 추가 데이터 선행(2) 불요 — 데이터는 완비, 결핍은 *메시지*다. 방향 전환(3) 불요 — Plan B가 이미 현 자산 위에 선다. **단, A3 보조지표는 집필과 병렬로 저비용일 때만 진행(메커니즘 강화 옵션).**

---

## 리스크 · 대안 (Plan B / C)

- **R1 (가장 큰 위험): D2에서 MAPPO@1000k가 NRPO를 추월.**
  → 대응(Plan B): C4를 *critic-free 메서드 내부 비교*로 한정("critic 없이 가장 강한 group-relative 변형"). MAPPO는 "critic 상한선(reference ceiling)"으로 위치시키고 경쟁 대상에서 제외. **C2(Signal Degradation)+C3(분석적 KL)이 여전히 논문을 지탱한다.** 이 논문은 처음부터 "벤치마크 승리" 논문이 아니라 "메커니즘 규명" 논문으로 포지셔닝하는 게 더 안전하다.

- **R2: D1에서 NRPO final이 M²GRPO에 명확히 밀림.**
  → 대응: 정직하게 "NRPO는 *peak* 성능 우위, M²GRPO는 *convergence 유지* 우위"로 양면 보고(이미 Discussion에 일부 존재). best-to-final gap을 *Signal Degradation의 정량 증거*로 재활용 — 약점을 기여로 전환. drift gap 표(이미 fig_nsize b에 있음)를 전면화.

- **R3: 통계력 부족으로 desk-reject(특히 ICRA/AAMAS).**
  → 대응: 투고처를 **RA-L 또는 workshop + arXiv 우선**으로 현실화(proposal의 mid-case와 일치). seed 확장은 저비용이므로 R3가 임박하면 D3와 병렬로 seed 5→10.

- **Plan C (차기 논문, 현 논문과 분리):** {MLP,Mamba}×{episode,step-neighbor} 교차격자로 M²GRPO 원논문의 *backbone-advantage confound* 해소. 이건 새 검증 주장이 있는 **독립 기여**다. 현 논문에 섞으면 통제를 깨므로 반드시 분리.

### 한 줄 요약 (1차)
**핵심 기여(Signal Degradation + 분석적 KL + Laplacian 동치)는 견고하다. 무너질 다리는 비교표(C4) 하나뿐이고, 그 결함은 두 footing(best-vs-final, MAPPO 50k)에서 온다. footing을 통일(D1, 무재학습)하면 즉시 투고 가능 수준이며, MAPPO 수렴 상한(D2)은 안전판이다. Mamba는 현 논문에 넣지 말고 Plan C로 분리하라.**

### 한 줄 요약 (▶ 2차 갱신, 2026-06-18)
**footing 통일(D1 실행) 결과 C4(벤치마크 승리)는 사망 — NRPO는 어떤 동일 기준으로도 M²GRPO를 못 이긴다(best 72.2 vs 73.0, drift 10.7 vs 5.2).** 하지만 이건 논문을 죽이지 않는다: 처음부터 이 논문의 진짜 자산은 순위표가 아니라 **C2(Signal Degradation 규명)+C3(분석적 KL이 critic-free drift를 완화)**였다. **메시지를 "GRPO 능가"에서 "새 실패모드 규명 + KL로 동급 회복"으로 재포지셔닝(Plan B)하면 데이터 완비 상태로 즉시 투고 가능.** go/no-go = **Conditional-Go(재포지셔닝 집필 D1′ 후 투고)**. 추가 데이터·방향전환 불요. 다음 수 = **A2-2 재포지셔닝 집필 즉시 진행.**
