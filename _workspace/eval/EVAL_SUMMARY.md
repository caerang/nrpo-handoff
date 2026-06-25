# NRPO 연구 종합 평가 — Executive Summary

**평가일:** 2026-06-11 · **방식:** 하네스 4인 에이전트 평가 (전략가·조사관·설계자·비평가) · **대상:** NRPO (Neighbor-Relative Policy Optimization) — GRPO를 군집 비행 제어에 적용

## 종합 평결

| 평가자 | 점수/등급 | 한 줄 |
|--------|----------|-------|
| 전략가 (프레이밍) | 2.5 / 5 | 주제·타이밍은 타당하나 H1이 데이터로 반증, 이론 앵커 과장 |
| 조사관 (참신성) | 위험 中~高 | 갭은 실재하나 핵심 novelty가 GRPO-GCC에 선점됨 |
| 설계자 (실험) | 2.0 / 5 | 정직성·재현성은 강점이나 비교가 결론을 지지 못함 |
| 비평가 (종합) | **1.8 / 5 · 강한 거절(현재 초안)** | 메인 주장이 저자 자신의 표로 자가 반박 |

**현재 상태로는 논문으로서 게재 가치가 낮다(top-tier 강한 거절).** 그러나 **회생 경로가 명확히 존재**하며, 그 발판은 이 연구의 진짜 강점인 정직성과 재현성이다.

## 단일 최대 결함 — 메인 주장의 자가 반박

헤드라인 "NRPO 72.2% > M²GRPO 67.8%"는 **NRPO=best eval vs baseline=final eval**의 비대칭 비교로 인공 생성된 우위다.
- 비평가 독자 검증: 저자 자신의 `paper-draft §5.4` 표에서 **동일 final 기준 시 NRPO 61.6% < M²GRPO 67.8%** → 메인 claim이 외부 추정 없이 저자 표로 반박됨.
- 추가로 MAPPO(50k steps) vs NRPO/M²GRPO(1,000k steps)의 20배 비대칭 예산을 같은 표에서 직접 비교.
- → 리뷰어가 가장 먼저, 가장 치명적으로 적발할 지점.

## 합의된 6대 약점 (3~4인 만장일치)

1. **비대칭 비교** (best/final 혼용 + 샘플 예산 20배 차) — 핵심 우위 소멸
2. **H1(sample efficiency) 사실상 기각** — 전 시점(50k~1000k)에서 NRPO가 두 baseline에 패배 → 평가 기준을 best-peak로 옮긴 goalpost 이동
3. **통계 부재** — seed 3개, 표준편차/유의성 검정 전무. 분산이 완전히 겹치는데 4.4%p를 "surpass"로 단정. 저자가 약속한 10-seed 미이행
4. **이론 앵커 과장** — "NRPO ≡ Graph Laplacian consensus"는 $L_{rw}$ 정의의 한 줄 재서술. Theorem 자격 없음(전략가·비평가 일치). 단 consensus *framing*은 차별화에 살릴 가치(조사관)
5. **기여-가설 불일치** — 데이터가 지지하는 진짜 기여(Signal Degradation 발견 + analytical KL)가 사전 가설 H1~H3 어디에도 없음
6. **미실행 가설로 서술** — H2(T sweep)·H3(Fiedler value) 실험 0건인데 narrative에 사용

## 참신성 — 갭 실재 + novelty 생존 (2026-06-11 게이트 분석으로 갱신)

- M²GRPO의 3대 약점(episode-level advantage / 이웃 advantage 미반영 / KL 부재)은 본문 전문 확인 결과 **모두 실재** (검색 부족 아님).
- **[정정] GRPO-GCC 선점 우려는 본문 수식 확인 결과 기각됨 → 게이트 GO.** 1차 조사(abstract 기반)에서 "GRPO-GCC(2510.08607)가 contribution 1을 선점"이라 본 것은 오독이었다.
  - GRPO-GCC 본문 §3.2 식(3): advantage는 **episode-level**이며 비교 그룹은 한 에이전트가 샘플링한 **G개 후보 행동(표준 GRPO)**. 공간 이웃은 **보상 함수 안에만** 들어가고 advantage 정규화에는 안 들어감 → 이웃 baseline inter-agent 비교 없음.
  - 따라서 NRPO의 **C1(step-level + 공간 이웃 inter-agent baseline)은 선점되지 않고 생존.** C2(Laplacian)·C3(Signal Degradation)·C4(analytical Gaussian KL)는 GRPO-GCC에 아예 부재.
- **잔여 novelty 위협은 GRPO-GCC가 아니라 GiGPO(2505.10978, step-level group)·STAS(2304.07520, spatial credit).** → "step-level 단독"/"spatial 단독" 주장 금지. **방어선 = 결합(step-level + spatial inter-agent baseline + Laplacian 동치 + 연속제어 formation 도메인).**
- **Related Work 필수 보강:** GRPO-GCC·STAS·GiGPO 추가 + 명시적 선긋기. (누락 시 "선행 미숙지" reject 사유는 유효)
- 표현 가드: "최초로 group을 공간 이웃으로 재정의" 같은 절대 표현 금지 → "연속제어 swarm formation에서 step-level inter-agent 이웃 baseline을 최초로"로 한정.

> 상세: `eval_grpogcc_novelty_gate.md`

## 방어 가능한 진짜 기여 (회생의 자산)

1. **Signal Degradation 실패모드** — 좋은 정책 수렴 시 이웃 보상 std→0 → advantage가 노이즈화 → 정책 드리프트. GRPO 변종 고유 불안정성의 식별·특성화.
2. **Analytical Gaussian KL (log-std anchoring)** — 위 불안정성에 대한 처방. 검색상 정확한 선행 없음.
3. (보조) Laplacian random-walk **consensus framing** — Theorem이 아닌 Motivation으로 강등 시 GRPO-GCC와의 차별화 서사로 유효.

> 수혜자(GRPO 변종 설계자)가 명확한 메커니즘 인사이트. 단, 현재 σ^N(i)의 직접 측정·플롯이 없어 간접 증거(발산·best-final gap)만 존재.

## Publishable로 가는 최소 경로

**재포지셔닝: "성능/SOTA 논문" → "메커니즘 논문"** ("sample efficiency·SOTA" 주장은 현 데이터로 철회 권장)

| 필수 보강 | 내용 | 효과 |
|----------|------|------|
| ① 평가 기준 통일 + 통계 | best/final 일관 + seed≥5 + 유의성 검정 | 비교 신뢰성 회복 |
| ② σ^N(i) 직접 측정·플롯 | Signal Degradation의 직접 증거 | 핵심 기여 입증 |
| ③ 이웃 정의 ablation | full graph 외 k-NN/degree 등 (현재 코드 미구현) | NRPO 정체성 검증 |
| ④ Related Work 보강 | GRPO-GCC·STAS·GiGPO 추가 + 명시적 선긋기 | reject 사유 제거 |

**예상 공수 ~2~3주.** 도달 가능 venue: ②+① 만으로 **워크숍 즉시**, 전체 보강 시 **RA-L/IROS borderline**. top-tier는 현 데이터로 비현실적.

## 냉정한 한 줄 평결

> 현재 초안은 "성능 우위" 주장이 저자 자신의 데이터로 반박되어 게재 불가다. 그러나 정직하게 기록된 **Signal Degradation 발견과 KL 처방**을 중심으로 메커니즘 논문으로 재포지셔닝하면, 워크숍~중위 로보틱스 학회 수준의 가치 있는 논문으로 회생 가능하다.

---
*세부 근거: `eval_strategist.md`, `eval_surveyor.md`, `eval_architect.md`, `eval_reviewer_final.md`*
