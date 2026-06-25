# A3b 실험 결과 및 분석 — Signal Degradation 학습-시점 동역학

작성: 2026-06-22 · 분석 스크립트: `scripts/analyze_a3b.py` (tensorboard 곡선 추출, 3-seed)
관련: `docs/a3b-execution-plan.md`(계획), `docs/sd_metrics.md`(A3a 정적 증거), `docs/result_summary.md`(matched footing).

> **요약(정직판)**: A3b는 (1) **재현성**과 (2) **KL이 eval drift를 ~2.6× 완화함을 학습 궤적에서** 확인했다.
> 그러나 계획서가 예측한 인과 *메커니즘* — "no-KL은 σ 붕괴 구간에서 adv-std·grad-norm이 noise로 치솟고,
> KL=0.1이 그 스파이크를 억제" — 은 **데이터로 지지되지 않았다**. adv-std는 양쪽 다 평평하고(z-score라 O(1)),
> grad-norm은 양쪽 다 후반에 상승하며 KL에서 오히려 약간 높다. 결과적으로 SD→drift는 **gradient 크기 폭발이
> 아니라 정책 공간의 *방향성* random walk**이며, KL은 크기를 줄이는 게 아니라 **복원력(restoring force)**으로
> 순(net) drift를 줄인다. 이 정정된 해석이 본 분석의 핵심이다.

---

## 1. 실험 개요

| 항목 | 값 |
|------|----|
| 목적 | SD→drift 인과를 *수렴된 best.pt 스냅샷*(A3a)에서 *학습 중 동역학*으로 승격 (reviewer M2) |
| 설정 | N=5, G=10, 1000 ep, lr=3e-4, adv_clip=5.0, kl_ref_update_interval=50, lr_decay=1.0 |
| 비교 | **β=0 (no-KL)** vs **β=0.1 (KL)**, 각 3 seed |
| 신규 로깅 | `train/{nbr_sigma, adv_std, grad_norm, log_std}` (per-episode) — read-only |
| Run ID | KL: `2026-06-22_10-49-38_a3b_kl01` · no-KL: `..._a3b_nokl` |

---

## 2. 재현성 게이트 (필수) — ✅ 통과

로깅이 학습에 무영향(read-only)임을 증명하는 게이트. β=0.1 재학습이 원래 대표 run을 재현해야 한다.

| Seed | A3b β=0.1 best 감소율 (ep) | 원본 `2026-05-27_17-40-22` | 일치 |
|------|---------------------------|---------------------------|:----:|
| 0 | **77.83%** (ep650) | 77.8% (ep650) | ✅ |
| 1 | **75.09%** (ep550) | 75.1% (ep550) | ✅ |
| 2 | **63.83%** (ep450) | 63.8% (ep450) | ✅ |

→ best 감소율·best episode 모두 일치. **로깅 read-only 확정 → `result_summary.md`·`tab:n5`·`tab:kl`·`tab:nsize`
숫자 전부 불변.** A3b는 *새 scalar 곡선만* 추가한다.

(참고: no-KL은 footing 통일 위해 1000ep로 재학습 — best 50.1/40.1/36.6, 1/3 pass. 원본 no-KL 1500ep
[58.1/40.1/36.6]과 seed 1·2는 동일, seed 0만 1000ep라 더 낮음. no-KL은 재현성 앵커가 아님.)

---

## 3. 학습-시점 동역학 (3-seed 평균±std)

초기 phase = ep[1,200] (σ 아직 큼), 후기 phase = ep[800,1000] (σ 붕괴·수렴 구간).

| 지표 | phase | **no-KL (β=0)** | **KL (β=0.1)** | 비고 |
|------|-------|-----------------|----------------|------|
| `nbr_sigma` (이웃 보상 σ) | early | 0.076±0.005 | 0.067±0.003 | |
| | late | 0.071±0.008 | **0.036±0.006** | KL이 **더** 붕괴 (formation 더 좋음) |
| `adv_std` (advantage std) | early | 1.834±0.017 | 1.848±0.014 | |
| | late | 1.776±0.019 | 1.789±0.033 | **양쪽 평평** (z-score=O(1)) |
| `grad_norm` | early | 0.290±0.012 | 0.280±0.004 | |
| | late | 0.413±0.036 | 0.441±0.028 | **양쪽 상승, KL이 약간↑** |
| `log_std` (end) | — | −0.580±0.013 | −0.617±0.029 | 둘 다 −0.50에서 하향 drift |
| **eval drift (m)** | — | **0.243±0.065** | **0.092±0.038** | **KL이 2.65× 작음** ✓ |
| eval best (m) | — | 0.495±0.055 | 0.238±0.055 | KL이 훨씬 좋음 |

**Head-to-head (후기 phase, no-KL/KL 비율):**

| nbr_sigma | adv_std | grad_norm | **eval drift** |
|:---:|:---:|:---:|:---:|
| 1.99× | 0.99× | 0.94× | **2.65×** |

---

## 4. 해석 — 무엇이 확인되고 무엇이 반증되었나

### 4.1 ✅ 확인: KL이 eval drift를 학습 궤적에서 ~2.6× 완화

eval formation error의 best→final drift가 no-KL 0.243m vs KL 0.092m로 **2.65× 감소**. 이는 `result_summary.md`의
감소율 기준 drift gap(no-KL 20.0pp → KL 10.7pp, ≈1.9×)과 같은 방향·규모이며, **A3a의 수렴된 best.pt
스냅샷 증거를 "학습 전 구간에서 KL이 drift를 억제한다"는 동역학적 관찰로 승격**한다. (M2의 절반을 닫음.)

### 4.2 ✗ 반증: "grad-norm/adv-std 스파이크를 KL이 억제" 메커니즘은 미관측

계획서의 가설 그래프(σ↓ → adv-std·grad-norm noise 폭증 → KL이 스파이크 억제)는 데이터와 맞지 않는다.

- **adv_std는 양쪽 다 ~1.78로 평평**(late/early 0.97×). advantage가 z-score라 정의상 O(1)을 유지하기 때문
  (A3a의 "σ 100× 감소해도 |A| O(1)" 결과와 정합). → adv-std는 SD를 구분하는 신호가 **아니다**.
- **grad_norm은 양쪽 다 후기에 상승**(no-KL 1.43×, KL 1.58×)하고 **KL이 오히려 약간 높다**(0.441 vs 0.413).
  KL 항이 loss에 gradient를 더하기 때문이기도 하다. → grad-norm 크기는 두 config를 **구분하지 못한다**.
- **nbr_sigma는 KL에서 *더* 붕괴**(0.036 vs 0.071, 1.99× 작음). KL이 더 좋은 formation에 도달해 이웃 보상이
  더 비슷해지기 때문. → σ 붕괴는 정책 품질의 *결과*이지, drift의 구분자가 아니다.

### 4.3 ✅ 정제된 메커니즘 (데이터가 말하는 실제 그림)

세 지표(σ, adv_std, grad_norm)가 두 config에서 거의 같은데도 **eval drift만 2.6× 차이** — 이것이 핵심이다.

> SD drift는 **gradient 크기 폭발이 아니라 정책 공간의 *방향성(directional) random walk***다. advantage는
> z-score라 크기가 항상 O(1)(adv_std 평평)이고, 그래서 매 업데이트의 grad_norm도 비슷하다. 차이는 gradient의
> *방향*에 있다: KL의 복원항이 noise 방향 이동을 매 step 되돌려, **크기는 같아도 순(net) 변위를 줄인다.**

가장 강한 증거는 **역설적 정합**이다: KL은 σ가 *더* 작은데도(증폭계수 $1/(\sigma+\epsilon)$가 더 큼 → 더 심한
증폭 환경) drift는 *더 작다*. 이는 "KL이 증폭 자체를 줄인다"가 아니라 "**KL의 복원력이 증폭된 noise보다 더 크게
정책을 좋은 상태로 되돌린다**"는 뜻이다. log_std가 KL에서 더 내려간 것(−0.617 vs −0.580)도 모순이 아니다 —
ref가 50ep마다 현재 정책으로 갱신되는 *moving* reference라, 장기적으로 σ는 따라 내려가되 *window 내 폭주*만 막는다.

---

## 5. 논문(M2) 함의 — 주장 가능/불가능 경계

| 주장 | 가능? | 근거 |
|------|:----:|------|
| "KL이 학습 전 구간에서 drift를 ~2× 억제한다" | ✅ | §4.1 (eval drift 2.65×, 동역학적) |
| "no-KL은 σ 붕괴 후 grad-norm이 noise로 치솟는다" | ❌ | §4.2 (grad-norm 양쪽 상승, KL이 더 높음) |
| "KL이 grad-norm/adv-std 스파이크를 억제한다" | ❌ | §4.2 (adv-std 평평, grad-norm 미억제) |
| "SD는 크기 폭발이 아니라 방향성 drift이고 KL은 복원력으로 작동" | ✅ | §4.3 (σ 더 작아도 drift 더 작음) |

→ **논문 반영 시 표현 정정 필수**: best.pt 기반 "amplification(Fig 2)→drift(Fig 3)" 사이의 학습-시점 그림은
"grad-norm 스파이크" 프레임을 **버리고**, "KL이 drift를 궤적 전체에서 절반으로 줄인다(eval 곡선) + advantage
크기는 z-score라 양쪽 O(1)로 동일(adv_std 평평) → 차이는 방향성이고 KL은 복원력"으로 서술해야 한다. 이는
m5에서 이미 "Learning Dynamics 절"의 거짓 수치를 삭제한 것과 같은 정직성 기조다. **거짓 메커니즘을 그리지 말 것.**

---

## 6. 결론 및 다음 단계

- **A3b 성과**: 재현성 확인(표 불변) + KL의 drift 완화를 동역학으로 입증(M2 절반 해소).
- **A3b 교훈**: 사전 가설한 grad-norm-spike 메커니즘은 반증됨 → SD의 본질은 방향성 drift, KL은 복원력.
  이는 논문의 SD 서술을 더 정확하게 만든다(약점이 아니라 정밀화).
- **다음 단계**:
  1. `fig_sd_train` 생성 — 단, 정직한 패널로: (a) eval error 궤적 no-KL vs KL (drift gap 가시화),
     (b) log_std/σ 궤적(둘 다 내려가되 KL이 안정적으로 낮은 error 유지), (c) adv_std 평평·grad_norm 유사를
     *명시적으로* 보여 "크기가 아니라 방향" 논지를 뒷받침. (grad-norm 스파이크 그림 금지.)
  2. 논문 SD §Empirical Evidence 문단을 §5 경계에 맞춰 재서술 + 8p fit 결합.
  3. `CLAUDE.md`·`a3b-execution-plan.md` 체크리스트에 "M2 부분 해소 + 메커니즘 정정" 기록.

> 원자료: `results/nrpo/2026-06-22_10-49-38_a3b_{kl01,nokl}/seed_*/logs/` (tensorboard),
> `experiment_results.json`(eval 요약). 재분석: `python scripts/analyze_a3b.py`.
