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
| self+level **episode** KL=0.1 (selfep_lv) | 86.6±0.2 |
| self+level episode **KL=0** (selfep_lv_nokl) | 83.3±0.4 |
| M²GRPO (episode self, KL없음, train_m2grpo) | 67.8±14.8 |

- raw Δ(이웃X)=87.5 vs neighbor+Δ 최적=85.0 → 차이 -2.5 (클수록 이웃 기여↑, ~0이면 **Δ가 전부, 이웃 무의미**).
- self+Δ=87.9 vs neighbor+Δ 최적=85.0 → 차이 -2.9 (이웃이 self-baseline 대비 더 주는가).
- **KL통제 step vs episode**: step(86.5) − episode(86.6) = **-0.1** (동일 코드·KL → 이게 순수 step-level 효과. 크면 step-level이 진짜 레버).
- **KL artifact 점검**: episode-self KL통제(86.6) vs M²GRPO KL없음(67.8) = +18.9 (~0이면 KL 무관=M²GRPO 재현, 크면 KL/구현이 일부 설명).
- **KL 격리 (결정)**: episode-self KL=0.1(86.6) − KL=0(83.3) = **+3.3** = KL의 순수 효과 (동일 코드·advantage).
- **train 잔차**: episode-self KL=0(83.3) vs M²GRPO(67.8) = +15.5 (KL 빼도 남는 train_nrpo vs train_m2grpo 차이; ~0이면 KL이 전부).
