# A1+C1 ablation 결과 — V-formation N=5 (Phase 2 판정)

matched footing = **final%**. NRPO는 best%/drift(=best−final) 부수 기록. mean±std(3 seed).

| run_id | α | signal | final% | best% | drift |
|---|---|---|--------|-------|-------|
| a100_lv | 1.0 | level | 65.7±2.4 | 69.6±3.1 | 3.9±3.9 |
| a075_lv | 0.75 | level | 68.2±7.1 | 69.1±7.3 | 0.8±1.2 |
| a050_lv | 0.5 | level | 60.6±13.5 | 60.8±13.7 | 0.2±0.3 |
| a100_imp | 1.0 | improvement | 80.5±3.8 | 85.5±0.8 | 5.0±3.2 |
| a075_imp | 0.75 | improvement | 82.5±3.2 | 85.7±0.0 | 3.2±3.2 |
| a050_imp | 0.5 | improvement | 85.0±1.3 | 86.6±0.6 | 1.6±0.7 |
| a000_lv | 0.0 | level | 36.0±17.8 | 44.7±7.4 | 8.7±11.1 |
| a000_imp | 0.0 | improvement | 87.5±0.3 | 88.0±0.3 | 0.5±0.1 |
| **m2grpo N5** | – | – | **67.8±14.8** | – | – |

## 사전등록 판정

기준점: 현재 NRPO(a100_lv) final% = **65.7±2.4**, M²GRPO = **67.8±14.8**

**P-A1** (α<1 level이 현 NRPO 초과 = 부분 common 복원 효과):
  - a075_lv: 68.2  (Δ vs 현NRPO +2.5)
  - a050_lv: 60.6  (Δ vs 현NRPO -5.1)
  - a000_lv: 36.0  (Δ vs 현NRPO -29.7)

**P-C1** (Δ improvement ≥ level, 동일 α):
  - α=a100: imp 80.5 vs lv 65.7  (Δ +14.8)
  - α=a075: imp 82.5 vs lv 68.2  (Δ +14.3)
  - α=a050: imp 85.0 vs lv 60.6  (Δ +24.4)

**P-best** (최적 셀 vs M²GRPO parity):
  - 최적 셀 = **a000_imp** final% 87.5±0.3
  - M²GRPO 67.8±14.8  → Δ(best−M²GRPO) = **+19.7**
  - parity(차이 ≤ seed std): **False** | 최적이 현NRPO 초과: **True**

## 귀인 (Δ가 이웃 때문인가, 일반 Δ-shaping 때문인가)

| 셀 | final% |
|---|--------|
| neighbor+Δ (a100_imp) | 80.5±3.8 |
| neighbor+Δ (a050_imp, 최적) | 85.0±1.3 |
| raw Δ, 이웃X (a000_imp) | 87.5±0.3 |
| self+Δ step (self_imp) | 87.9±0.3 |
| self+level step (self_lv) | 86.5±1.7 |
| self+level **episode** (selfep_lv, KL통제) | 86.6±0.2 |
| M²GRPO (episode self, KL없음) | 67.8±14.8 |

- raw Δ(이웃X)=87.5 vs neighbor+Δ 최적=85.0 → 차이 -2.5 (클수록 이웃 기여↑, ~0이면 **Δ가 전부, 이웃 무의미**).
- self+Δ=87.9 vs neighbor+Δ 최적=85.0 → 차이 -2.9 (이웃이 self-baseline 대비 더 주는가).
- **KL통제 step vs episode**: step(86.5) − episode(86.6) = **-0.1** (동일 코드·KL → 이게 순수 step-level 효과. 크면 step-level이 진짜 레버).
- **KL artifact 점검**: episode-self KL통제(86.6) vs M²GRPO KL없음(67.8) = +18.9 (~0이면 KL 무관=M²GRPO 재현, 크면 KL/구현이 일부 설명).

---

## 통제 판정 (2026-06-29) — step-level도 레버 아님, 진짜 차이는 train 설정(KL 유력)

| 셀 | final% | baseline | 해상도 | KL | code |
|----|--------|----------|--------|----|----|
| self+level **episode** (selfep_lv) | 86.6±0.2 | self | episode | 0.1 | train_nrpo |
| self+level step (self_lv) | 86.5±1.7 | self | step | 0.1 | train_nrpo |
| M²GRPO | 67.8±14.8 | self | episode | 0 | train_m2grpo |

- **step − episode = −0.1** → **step-level은 레버 아님** (앞선 "step-level +18.7" 해석 **철회**).
- **selfep_lv(86.6) − M²GRPO(67.8) = +18.9**, 그런데 **둘 다 episode self-baseline** → 차이는 advantage 공식이 아니라 **train_nrpo 설정(KL=0.1 등) vs train_m2grpo(KL 없음).**
- 같은 train_nrpo+KL서 neighbor+level(65.7) ≪ self(86.5) → self≫neighbor (이웃 재확인 사망). 그러나 M²GRPO가 이미 self라 **M²GRPO 대비 유일 차이 = train 설정.**

**재해석:** advantage 혁신(neighbor/step/Δ/α) 전부 M²GRPO를 이기는 레버 아님. 85% 이득은 **KL 정규화(유력)** 등 학습 설정에서. → **"M²GRPO+KL"이면 ~86 예상** → 알고리즘 신규성 ≈ 0 수축 위험.

**결정 테스트(실행 중, detached `selfepnokl`)**: selfep_lv를 **KL=0**으로. ≈67.8이면 **KL이 전부**, ≈86이면 다른 train 요인. run_id selfep_lv_nokl_s*.
