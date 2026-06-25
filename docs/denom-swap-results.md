# 분모 교체(non-collapsing normalizer) cheap-test 결과

실행: 2026-06-25 · Run: `results/nrpo/2026-06-25_18-38-15_denom_{neighbor,global,running}` (results/는 gitignore라 숫자를 여기 보존)
설정: N=5, KL=0.1, 1000ep, 3 seeds, lr=3e-4, adv_clip=5.0. 구현: `compute_nrpo_advantages(sigma_mode=...)` (분자=이웃-상대 잔차 유지, 분모만 교체).

## 결과 (matched footing, mean over 3 seeds)

| method | best | final | **drift(b−f)** |
|--------|:---:|:---:|:---:|
| `neighbor` (대조군, 기존) | 69.8 | 57.4 | **12.4** |
| **`global`** (배치 잔차 std) | 69.6 | 65.7 | **3.9** |
| `running` (잔차 std EMA) | 57.2 | 54.3 | 2.9 |
| — M²GRPO (ref) | **73.0** | **67.8** | 5.2 |
| — NRPO+KL 원본(ref, `05-27`) | 72.2 | 61.6 | 10.7 |

seed별(예: global): s0 66.2/63.6, s1 73.7/64.4, s2 69.1/69.1.

## 판독 (정직)

- **✅ 메커니즘 가설 입증**: 분모 교체가 drift를 죽인다 — neighbor 12.4 → global **3.9**, running 2.9 (둘 다 M²GRPO 5.2보다 낮음). *"분모 붕괴가 drift의 원인"*이라는 SD 진단이 **인과적으로 확인**됨. global은 **best도 안 깎임**(69.6 ≈ neighbor 69.8).
- **❌ 그래도 M²GRPO를 못 이김**: global final 65.7 **< 67.8**(−2.1pp), best 69.6 **< 73.0**(−3.4pp). global이 이긴 건 *drift(안정성)뿐, 성능 아님*. 2.1pp는 seed 분산 내 → 20시드로도 잘해야 무승부.
- **`running`은 best 붕괴**(57.2) — 트리아지 Risk-1 실현: EMA 분모가 커서 언더핏.
- **💡 메타 발견**: 원본의 "best 72.2 ≈ M²GRPO 73.0 동률"은 부분적으로 *불안정성의 산물*. 안정화하면 진짜 best는 ~69.6 < 73.0 → **NRPO는 고쳐도 성능 우위 없음**(분모 교체는 drift 부채만 제거, 우위는 못 만듦).

## 결론 → 다음 수

- **"NRPO가 M²GRPO를 이긴다"(V-formation)** = **Kill** (고쳐도 best·final 모두 뒤짐).
- **남는 positive 기여**: 작동하는 SD fix(drift 제거) + "peak는 불안정성의 산물" 메타통찰.
- **win을 노리는 유일 경로**: large-N + sparse-local formation(local credit이 스케일에서 sharp, M²GRPO self-baseline은 열화) → `docs/trend-test-plan.md`.

## Caveat
- 리팩터(분자/분모 분리)로 float 연산 순서가 미세 변경 → **neighbor 대조군이 과거 72.2를 bit-재현 안 함(69.8)**. 단 *이번 실험 내* 3 모드는 동일 코드라 *상호 비교는 유효*. (논문화 시 neighbor를 historical과 맞추려면 재현 점검 필요.)
