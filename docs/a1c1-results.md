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
| self-baseline+Δ (self_imp) | 87.9±0.3 |
| self-baseline+level (self_lv) | 86.5±1.7 |
| M²GRPO (episode self) | 67.8±14.8 |

- raw Δ(이웃X)=87.5 vs neighbor+Δ 최적=85.0 → 차이 -2.5 (클수록 이웃 기여↑, ~0이면 **Δ가 전부, 이웃 무의미**).
- self+Δ=87.9 vs neighbor+Δ 최적=85.0 → 차이 -2.9 (이웃이 self-baseline 대비 더 주는가).

---

## 귀인 판정 (2026-06-29) — 이웃 아이디어 종합 반증

| 셀 | final% | 이웃 | 해상도 |
|----|--------|:---:|:---:|
| M²GRPO | 67.8±14.8 | ✗ | episode |
| neighbor+Δ 최적(a050_imp) | 85.0±1.3 | ✓ | step |
| raw Δ 이웃X(a000_imp) | **87.5±0.3** | ✗ | step |
| self+Δ(self_imp) | **87.9±0.3** | ✗ | step |
| self+level(self_lv) | **86.5±1.7** | ✗ | step |

**결정적 발견:**
1. **이웃은 레버 아님 — 약간 해로움**: raw Δ(87.5)·self+Δ(87.9) > neighbor+Δ(85.0). 이웃 빼면 더 나음.
2. **진짜 레버 = step-level credit**: self+level(86.5, step) vs M²GRPO(67.8, episode) = +18.7. 이웃·Δ 없이 step-level만으로 대부분 이득.
3. Δ는 소폭(+1~2), α-shift는 마진.

→ **a050_imp=85%가 M²GRPO를 이긴 건 이웃이 아니라 step-level 때문.** 귀인 없이 "NRPO 승리" 썼으면 거짓일 뻔(red-team 성공).

**NRPO/이웃 아이디어 = 종합 반증 (3회):** V원판 패배 + grid 모든 N 패배(trend KILL) + α/Δ로 고쳐도 이웃 무가치. → 이웃-상대 credit 스레드 **종료.**

**살아있는 단 하나: "step-level critic-free credit"** (이웃 무관). 단 정직한 단서 2:
- **KL confound**: self+* = train_nrpo(KL=0.1), M²GRPO = train_m2grpo(KL 없음). step vs episode를 *동일코드·동일KL*로 통제 안 됨 → +18.7 일부는 KL/구현 차이일 수 있음.
- **과제 특유 의심**: V reward ≈ −(formation error) = eval 지표 음수 → Δr이 거의 완벽한 progress 신호라 step credit이 trivially 정렬. 매끄러운 진척신호 아닌 과제선 미전이 가능.

**다음 (택1):**
- (P) **step-level pivot**: "step-level self-baseline(critic-free)이 episode-level M²GRPO를 크게 개선"을 *동일 코드·동일 KL*로 통제 검증(episode vs step self-baseline within train_nrpo) + 2nd 과제(reward≠eval-metric)로 일반화. 살면 M²GRPO 비판/개선 논문(이웃 버림).
- (S) **재평가**: 이웃 죽었고 step-level도 과제특유 의심 → 도메인 전환(외란 regime) 또는 프로젝트 방향 재검토.
