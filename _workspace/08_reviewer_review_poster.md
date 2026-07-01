# 포스터 적대적 리뷰 — poster.main_v1 (2026-06-29)

대상: `docs/poster-en/poster.main_v1.tex` (KAIA 2p). 기준: top-tier 리뷰어, 국내 포스터 감안.
초점: ① 군더더기·중복 ② 논리 흐름 빈틈 ③ 불필요·주의분산 내용.

## 종합 평가
정직한 음성/진단 포스터로 *프레임은 깔끔*하나, **(a) 통계적 과대주장과 (b) "목적에 blind한데 어떻게 40–60% 학습하나"라는 논리 공백**이 핵심 약점. novelty는 저자도 인정하듯 얇음(국내 포스터엔 치명적 아님). **등급: 경계(borderline) — 위 두 논리 결함만 고치면 포스터로 견고.**

- **강점**: ① 정직한 음성 프레임(과대 없음) ② common/differential 메커니즘이 진짜 명료 ③ 리고 신호(matched footing·사전등록 반증·귀인).
- **핵심 우려**: ① "every N / never" 통계 미지지 ② blind↔40–60% 학습 모순 미해소 ③ "spectral characterization"이 사실 한 줄 항등식이라 novelty 과포장.

---

## Major (reject 사유 우선)

**M1. 통계적 과대주장 — 자기 데이터가 반박.** §C "NRPO never gains an advantage ... at every N" + Abstract "trails M²GRPO at every N". 그러나 n=3, M²GRPO std가 N=5 ±24·N=20 ±19. → N=5(39.2 vs 57.0)·N=20(60.0 vs 61.9)는 *노이즈 내*. 게다가 §C가 "(M²GRPO's seed variance is large)"로 *스스로 인정*하며 같은 문장서 자기 주장을 깎음.
→ **개선**: "every N/never" 삭제. 주장을 **(i) 추세 부재 + (ii) 분산 작은 N=50서 −16.0**에 고정. 예: "NRPO는 N↑서 우위로 기우는 추세가 없고, 분산이 작은 최대 N=50서 16pp 열세다."(Abstract·C·G 동기화)

**M2. "목적에 구조적으로 blind"인데 어떻게 40–60% 학습?** D는 "advantage가 협력 목적을 discard, rank만 남김 → 목적에 blind." 그러나 데이터의 NRPO는 N=50서 57.7% 감소를 *달성*(학습함). 신호가 목적과 직교면 왜 학습되나 — 명백한 논리 공백. Abstract "provably blind"도 데이터와 충돌.
→ **개선**: "blind"를 정확히. 차등 모드는 목적과 *부분 상관*(이웃보다 내 오차 줄이면 절대 오차도 대개 ↓)이라 NRPO도 *부분* 학습하나, common mode 제거가 **천장을 낮추고 drift를 더한다**(=0으로 만드는 게 아님). 한 문장으로 "blind"→"common-mode 성분만큼 신호 손실 + 천장 저하"로 정정.

**M3. novelty 과포장 — "spectral characterization".** 기여로 내세운 "precise spectral characterization"의 실체는 `L_rw·1=0`(정의 한 줄). §B가 "standard in consensus control"이라 정직히 밝히면서 *동시에* §F·G서 이를 기여로 포장 → 리뷰어는 "trivial을 characterization이라 부른다"고 읽음.
→ **개선**: 기여를 **경험적·실무적 경고**로 재배치 — "현대 GRPO-MARL 세팅에서 그룹을 공간이웃으로 재정의하는 건 막다른 길이고, 겉보기 이득은 튜닝 아티팩트다(재현가능 cautionary result)." 한 줄 항등식은 *설명 도구*로만, '기여'라 부르지 말 것.

**M4. "two graph families" 과장.** §C·G "two graph families(V full + grid sparse)". 둘 다 reward≈−formation_error로 *보상 구조 동일*(=common-mode에 목적이 실리는, 메커니즘상 유일하게 중요한 차원이 같음). "families"는 일반성 과대.
→ **개선**: "two graph topologies of the same task"로 약화 + 보상 구조가 공유됨을 명시(Limitations에 있으나 본문 표현이 oversell).

---

## Minor (군더더기·중복·흐름)

**m1. Laplacian 서사 4회 반복**(Abstract·B·D·G). 2p에 과함.
→ Abstract 1회 언급 → D서 유도 → **G는 재유도 말고 design rule만**. G의 "its advantage numerator is a graph Laplacian that annihilates..." 삭제.

**m2. §B 방어성 filler.** "what is new here is its consequence for group-relative credit assignment, developed below." — novelty 방어 + "developed below" 포인터 = 군더더기, 오히려 thinness 환기.
→ "standard in consensus control [cite]"까지만 두고 뒷 절은 삭제.

**m3. §C 메타 코멘트.** "The load-bearing observation is ... which the mechanism below explains." 독자에게 증거 가중치를 지시 + 분산 인정으로 자기 약화.
→ 주장에 흡수, "load-bearing" 메타서술 삭제.

**m4. N=1000 서사 2회**(A "before building N=1000" + C "without building N=1000"). 두 번째는 *과정 자랑*이지 결과 아님.
→ A에 1회(동기)만, C서 삭제.

**m5. Abstract가 배경으로 시작.** 첫 2문장이 GRPO/M²GRPO 정의(배경). 포스터 초록은 질문/발견을 앞세워야.
→ 첫 2문장 1문장으로 압축, "We ask whether..."를 앞으로.

**m6. §A "NRPO is weak at small scale" 무근거 단정.** 포스터 내 증거 없이 주어짐.
→ 한 수치로 짧게 뒷받침하거나 "prior work에서"로 명시.

**m7. 용어 churn.** self-baseline / episode-level self-baseline / episode-level baseline / other-environment average(동일); differential mode / rank / relative rank. 각 1개로 통일.

**m8. §E 숫자 스캐폴딩 부족.** 87.9 vs 85.0, −0.1, +3.3이 조건 없이 투하(=V N=5). 포스터 독자에 dense.
→ "(V-formation, N=5)" 3단어 앵커 추가.

**m9. E↔D 연결 누락.** D(이웃이 구조적으로 나쁨)와 E(이득은 튜닝, 이웃은 무익)가 같은 결론의 두 각도인데 명시적 연결 없음.
→ E 끝에 "—즉 §D의 구조적 진단을 경험적으로 확인" 한 구절.

**m10. G "a factored fix collapses back to the self-baseline" 무증명 단정.** 흥미롭지만 포스터서 안 보임.
→ 한 줄 근거(합 목적의 difference reward = 자기 기여 ≈ self-baseline) 추가하거나 삭제.

## Nits
- "the form of a local consensus residual" (B): 인용 없이 비유 — olfatisaber로 충분, OK.
- Abstract "rather than a new state-of-the-art method": SOTA 운운 자체가 과한 대비 — "rather than a competitive method"로 톤다운 가능.

---

## 임팩트 Top 5 개선
1. **M1 통계 주장 고정**(every N→N=50+추세). 자기모순 제거 — 가장 먼저.
2. **M2 blind↔학습 모순 해소**(부분상관+천장저하). 논리 공백 메움.
3. **M3 novelty 재배치**(경험적 cautionary로, 한 줄 항등식을 기여라 안 함). reject 1순위 방어.
4. **m1 Laplacian 중복 제거**(G를 design-rule만). 2p 가독성↑.
5. **M4 "families"→"topologies"** + 보상구조 공유 명시. 일반성 과장 제거.

## 다음 개정 우선순위
M1 → M2 → M3 → (m1,m4,m2,m3) → 나머지 minor/nit.
대부분 *삭제·약화*라 분량 줄어 2p 유지에도 유리.
