# 외란 cheap-test 결과 — 이중해리 판정

matched footing=final%(eval formation error 감소, 외란 무관). mean±std(3 seed).

| method | λ=0 | λ=2 | Δ(λ2−λ0) |
|---|------|------|------|
| neighbor (σ=global) | 65.7±2.4 | 65.7±2.4 | +0.0 |
| self (step) | 86.5±1.7 | 39.7±15.5 | -46.8 |
| M²GRPO | 67.8±14.8 | 60.9±3.6 | -6.8 |

## 판정

**λ=0 (대조)**: neighbor 65.7 vs self 86.5 vs M²GRPO 67.8 → neighbor 무이득(또는 열세) 예상 확인: True
**λ=2 (외란)**: neighbor 65.7 vs self 39.7 (Δ+26.0) vs M²GRPO 60.9 (Δ+4.8)
  - neighbor가 self·M²GRPO 둘 다 초과: **True**

**robustness Δ(λ2−λ0)** (0=외란 무영향, 음수=degrade):
  - neighbor (σ=global): +0.0
  - self (step): -46.8
  - M²GRPO: -6.8

**이중해리 성립** (neighbor robust + λ=2서 우위): **True**

---

## 판정 + red-team (2026-06-29)

**이중해리 확인(양성, 프로젝트 첫 신규 양성):** λ=0 self압승(86.5>nbr65.7), λ=2 neighbor가 self(+26.0)·M²GRPO(+4.8) 초과. regime 역전.

**강한 부분:** neighbor가 공통 외란에 *증명가능 불변*(+0.0, bit-identical: r_i+c−mean(r_j+c)=r_i−mean r_j). self −46.8 붕괴, M²GRPO −6.8 열화. = "neighbor-relative credit은 common-mode 외란에 고유 robust" (선행조사: 외란 따름정리=유일 완전신규).

**약점(정직):**
1. M²GRPO 우위 약함(+4.8, 구간 겹침). 원인=iid per-step 외란이 episode-level서 평균상쇄(−6.8만). **시간상관(AR1/random-walk/episode-상수) 외란이면 M²GRPO도 크게 흔들려 우위 선명화 예상** → 다음 실험.
2. 합성 additive reward shock → "rigged" 비판 여지(물리 wind이 더 강하나 어려움). 메커니즘 시연으론 방어 가능(eval 외란 무관).
3. n=3, 단일 과제, 검정 없음.

**다음(싸게):** (1) **시간상관 외란**(AR1/episode-상수)로 재실행 → M²GRPO 상대 우위 선명화. (2) 살면 seed 확장+검정 + 2nd 과제. (3) 그 후 "예측+검증된 double-dissociation" 논문(C4=해석·인용, SD=DARLING 인용, Δ=PBRS 삭제/증명).
