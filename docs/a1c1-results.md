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
  - 최적 셀 = **a050_imp** final% 85.0±1.3
  - M²GRPO 67.8±14.8  → Δ(best−M²GRPO) = **+17.3**
  - parity(차이 ≤ seed std): **False** | 최적이 현NRPO 초과: **True**

---

## 판정 + 정직한 red-team (2026-06-27)

**캘리브레이션 확인 ✅**: a100_lv(α=1,level) final 65.7 = denom-swap global 결과(65.7) 재현,
m2grpo N5 67.8 = 역사적 V N=5 결과 재현 → setup 정상, control·baseline 신뢰 가능.

### 사전등록 판정
- **P-A1 (α-shift 단독) = 약함/미지지**: level에서 α<1은 마진(α=0.75 +2.5, α=0.5 −5.1, α=0 −29.7). **α 단독은 주 레버 아님.**
- **P-C1 (Δ improvement) = 강하게 지지**: 모든 α에서 imp ≫ level (+14.8 / +14.3 / +24.4). **Δ가 진짜 레버.**
- **P-best = 사전 천장(parity) 초과**: 최적 a050_imp(α=0.5+Δ) final **85.0±1.3** > M²GRPO 67.8±14.8 (**+17.3**), 현 NRPO 65.7 (**+19.3**). 분산도 훨씬 작음(±1.3 vs ±14.8).

### 🚩 red-team — "천장을 넘으면 먼저 confound를 의심하라"
사전 천장(parity)을 +17 초과 = **축하가 아니라 경보**. 가장 큰 의심:

1. **레버는 neighbor가 아니라 Δ일 수 있다 (귀인 미완).** improvement 셀은 여전히 neighbor를 쓰지만,
   **"α=0 + improvement"(raw Δ, 이웃 없음) 셀이 없다.** 그게 ~85%면 → **이웃은 무의미, 순수 Δ-shaping이 전부**
   → "neighbor-relative가 이긴다"는 *주장 불가*. 그게 나쁘면 → neighbor+Δ 조합이 본질.
   → **다음 필수 cheap 실험: `a000_imp`(α=0,imp) + 가능하면 `self-baseline+Δ`(M²GRPO식 step-level).**
2. **Δr은 telescoping → potential-based shaping(Φ=reward).** Σ Δr = r_T − r_0. 즉 C1은 사실상
   카탈로그 **A3(potential-based shaping)**를 우연히 구현 — 이론적으로 안전·dense라 잘 되는 게 *설명됨*.
   하지만 이건 **어떤 method든 쓸 수 있는 일반 트릭**이라 NRPO 고유 기여가 아닐 수 있음(M²GRPO+Δ도 오를 것).
3. **n=3, 단일 과제(V N=5), 의심스러운 저분산**(a075_imp best% std 0.0). 통계검정·seed확장·일반화 전엔 주장 금지.
4. **eval 무결성 ✅**: eval은 deterministic policy의 formation error 감소(held-out seed)라 advantage와 독립 →
   85%는 *진짜* 성능. 단 reward≈−formation_error라 Δr이 거의 완벽한 dense progress 신호 → **이 과제 특유일 수 있음.**

### 결론
**Δ(개선 비교)가 V N=5에서 크고 안정적인 이득을 주는 건 진짜.** 하지만 **"NRPO/neighbor가 M²GRPO를 이긴다"는 아직 주장 불가** — 이득이 (a) 이웃 때문인지 (b) Δ-shaping(일반 트릭) 때문인지 **귀인이 안 끝남.** 다음: `a000_imp`(+self-baseline+Δ) 귀인 실험으로 이웃의 순수 기여를 분리 → 이웃이 살아있으면 seed확장+일반화, 아니면 "Δ-shaping" 일반 발견으로 정직하게 재포지셔닝.
