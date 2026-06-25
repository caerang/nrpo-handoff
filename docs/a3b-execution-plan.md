# A3b 실행 계획서 — Signal Degradation 학습-시점 인과 증거 (M2 닫기)

작성: 2026-06-19 · 상태: **계획 수립 완료, 실행은 새 세션에서 이어받음**

> 이 문서는 새 세션이 추가 컨텍스트 없이 그대로 실행할 수 있도록 자기완결적으로 작성한다.
> 관련: `docs/experiment-plan-section-A.md` §A3, `_workspace/08_reviewer_review.md`(M2), `docs/result_summary.md`.

---

## 0. 목적 — 무엇을 왜

**리뷰어 지적 M2 (Major):** SD→drift 인과가 *단일 best.pt 스냅샷의 상관*으로만 입증됨. fig_sd_amp는 "σ→0일 때 |A|가 O(1)로 증폭"(증폭의 *존재*)은 보이나, "그 증폭이 *학습 중 실제로 drift를 일으킨다*"(증폭→drift, *동역학*)는 못 보인다. 증거가 *수렴된 정적 정책* 롤아웃이기 때문.

**A3b가 닫는 것:** 학습 *중* per-update로 `(neighbor σ, advantage std, gradient norm, log_std)`를 β=0 vs β=0.1로 기록 → "**no-KL: σ 붕괴 구간에서 adv-std·grad-norm이 noise로 치솟고 eval error가 drift 시작 / KL=0.1: grad-norm 스파이크 억제, drift 절반**"이라는 동역학적 인과를 figure로 제시. → SD(1차 기여)를 상관에서 인과로 승격, M2 해소.

**핵심 전제 (rework 최소화의 근거):** 추가하는 로깅은 **read-only**(gradient/optimizer에 영향 0)다. 따라서 동일 시드 재학습은 원래 run의 best/final metric을 **그대로 재현**해야 한다. → **`result_summary.md`·`tab:n5`·`tab:kl`·`tab:nsize` 숫자는 불변**, A3b는 *새 scalar 곡선만* 추가한다. (Phase 3에서 재현성 검증 필수.)

---

## 1. Phase 1 — 로깅 패치 (TDD 필수)

> 프로젝트 정책: 코드 변경은 **테스트 먼저 → 실패 확인 → 구현 → 통과 확인** (`tests/test_m2grpo.py` 스타일). [[feedback-tdd]]

### 1a. `compute_nrpo_advantages` 확장 (`src/algorithms/nrpo.py:56–91`)
- 시그니처에 `return_stats: bool = False` 추가.
- 루프에서 per-agent `sigma`(line 85)를 누적 → `nbr_sigma_mean = mean over (i, G, T) of sigma`.
- `return_stats=True`면 `(advantages, {"nbr_sigma": nbr_sigma_mean, "adv_std": float(advantages.std())})` 반환, 기본 `False`면 **기존대로 advantages만** 반환(하위 호환).
- **테스트 먼저** (`tests/test_nrpo.py` 신규 또는 확장):
  - `return_stats=False` → 반환 타입이 ndarray (기존 호출부 무영향) 확인.
  - `return_stats=True` → `(ndarray, dict)` 이고 keys `{nbr_sigma, adv_std}` 존재, 손수 계산한 작은 입력(예: N=3, G=1, T=1, 알려진 보상)에서 nbr_sigma 값 일치 확인.

### 1b. `NRPO.update` 반환 확장 (`src/algorithms/nrpo.py:216–278`)
- `grad_norms = []` 추가, 루프 내 `grad_norm`(line 258)이 finite일 때 `grad_norms.append(float(grad_norm))`.
- `adv_std`는 update가 받는 `adv`(=buffer["advantages"]) 텐서에서 직접 `float(adv.std())` 계산 (compute 함수 거칠 필요 없음).
- result dict(line 270–277)에 추가:
  - `result["grad_norm"] = float(np.mean(grad_norms)) if grad_norms else 0.0`
  - `result["log_std"] = float(self.actor.log_std.detach().clamp(-3.0, 0.5).mean())` (clamp 적용값 = 실제 사용 σ 기준)
  - `result["adv_std"] = float(adv.std().item())`
- **테스트 먼저:** 작은 buffer로 `update()` 1회 → result에 `{grad_norm, log_std, adv_std}` 존재 + 전부 finite 확인.

### 1c. `train_nrpo.py` 로깅 추가 (advantage 계산부 + writer.add_scalar 구역, ≈ L231·L252–263)
- `compute_nrpo_advantages(..., return_stats=True)` 로 호출 변경 → `adv, adv_stats = ...`. buffer["advantages"]=adv 그대로.
- 매 ep 로깅 추가:
  - `writer.add_scalar("train/nbr_sigma", adv_stats["nbr_sigma"], ep)`
  - `writer.add_scalar("train/adv_std",  losses["adv_std"],  ep)`
  - `writer.add_scalar("train/grad_norm", losses["grad_norm"], ep)`
  - `writer.add_scalar("train/log_std",  losses["log_std"],  ep)`
- **smoke test:** `--n_episodes 20 --kl_coeff 0.0`, `0.1` 각 1 seed → tensorboard에 4개 새 scalar가 (상수 아닌) 곡선으로 기록되는지 확인.

**작업량:** 코드 3곳 + 테스트. S~M.

---

## 2. Phase 2 — 재현성·무영향 검증 (재학습 전 게이트)

로깅이 학습에 영향 없음을 증명해야 Phase 3 재학습이 원래 숫자를 재현한다.
- smoke(20 ep)에서 패치 전/후 `eval/formation_error` 곡선이 **동일**한지(동일 seed) 대조. 다르면 → 로깅이 RNG를 건드린 것 → 원인 제거(예: `.std()` 호출이 난수 안 씀, 안전).
- 통과 기준: 패치가 eval 곡선을 바꾸지 않음 + 4개 scalar 정상 기록.

---

## 3. Phase 3 — 재학습 (N=5, β=0 / β=0.1, 3 seeds)

**확정 하이퍼파라미터 (대표 run과 동일하게 맞출 것):** `lr=3e-4, adv_clip=5.0, kl_ref_update_interval=50, lr_decay=1.0, n_episodes=1000, G=10`.
- **β=0.1** → 원래 `2026-05-27_17-40-22` 설정 재현 (`--kl_coeff 0.1`).
- **β=0** → no-KL 설정 (`--kl_coeff 0.0`). (원래 no-KL 대표는 `2026-05-26_15-03-48`, 단 그건 1500ep — 동일 footing 위해 **1000ep로 통일** 권장.)

```bash
cd /mnt/a2g/home/hyeongdolee/workspace/swarm-grpo
RUN_KL=$(date +%Y-%m-%d_%H-%M-%S)_a3b_kl01
RUN_NK=$(date +%Y-%m-%d_%H-%M-%S)_a3b_nokl
docker compose run --rm swarm-grpo bash -c "
  for s in 0 1 2; do python src/train_nrpo.py --seed \$s --n_agents 5 \
    --kl_coeff 0.1 --lr_decay 1.0 --run_id $RUN_KL --note 'A3b KL=0.1 training-time SD logging'; done
  for s in 0 1 2; do python src/train_nrpo.py --seed \$s --n_agents 5 \
    --kl_coeff 0.0 --lr_decay 1.0 --run_id $RUN_NK --note 'A3b no-KL training-time SD logging'; done"
```
**예상 비용:** 2 config × 3 seed × 1000 ep ≈ **~3 GPU-h**.

**재현성 검증 (필수):** 새 β=0.1 run의 best 감소율이 원래 **77.8/75.1/63.8**(`result_summary.md`)과 일치하는지 확인.
- 일치 → 로깅 무영향 확인, **기존 표/숫자 전부 불변** (논문 본문 수치 수정 불요).
- 불일치 → 비결정성 원인 조사(시드·CUDA nondeterminism). 큰 차이면 새 숫자로 result_summary 재집계 필요(rework 발생 — 이 경우만).

---

## 4. Phase 4 — 그림 생성 (학습-시점 곡선)

`scripts/make_paper_figures.py` 확장 또는 신규 `scripts/make_sd_training_figure.py` (기존 tensorboard 로더 재사용). 새 run의 `train/{nbr_sigma,adv_std,grad_norm,log_std}` + `eval/formation_error`를 3-seed 평균±std로:
- **Panel (a):** β=0 vs β=0.1 — `nbr_sigma`(좌축)와 `eval/formation_error`(우축)를 학습 에피소드 축에. → "σ 붕괴 구간 이후 no-KL의 eval error가 drift 시작" (학습-시점 lead-lag).
- **Panel (b):** β=0 vs β=0.1 — `grad_norm`(및/또는 `adv_std`)를 학습 에피소드 축에. → **인과의 핵심:** no-KL은 σ 붕괴 후 grad-norm/adv-std가 noise로 치솟고, KL=0.1은 그 스파이크를 억제. (`log_std`는 보조: KL이 log_std를 ref 근처로 고정함을 보임.)
- 산출: `docs/paper-en/figs/fig_sd_train.pdf`. 캡션은 "training-time evidence: amplification(Fig 2) → drift(Fig 3)를 학습 동역학으로 연결".

**smoke:** 곡선이 단조 아닌 실제 동역학(σ 하강, no-KL grad-norm 상승)으로 찍히는지 눈으로 확인.

---

## 5. Phase 5 — 논문 반영 (EN만, KO 미반영)

- **SD §Empirical Evidence**에 `fig:sd_train` + 1문단 추가: "Training-time logging (Fig X) closes the causal chain: without KL, once $\sigma^{\mathcal{N}}$ collapses (ep ~X) the advantage std and gradient norm spike and the eval error begins to drift; with $\beta=0.1$ the gradient-norm spike is suppressed and the drift halves."
- **인과 표현 승격:** 리뷰어가 지적한 "consistent with" 류 hedge를, 이제 *학습-시점 증거*로 뒷받침되므로 인과 주장으로 복원 가능(단 과장 금지 — "the dynamics show" 수준).
- **재컴파일·검증:** undefined 0, 에러 0, 금지표현 0.
- **⚠️ 페이지 예산 충돌:** 새 figure는 +~1/3p → 현재 이미 8p 초과 상태를 악화. → **8페이지 fit 작업과 반드시 묶어서**(figure 추가분만큼 추가 축약, 또는 fig_sd와 통합 고려). 최종본 단계에서 함께 처리.

---

## 6. 위험·의존성 요약

| 항목 | 내용 |
|------|------|
| TDD | 코드 3곳 전부 테스트 먼저 (프로젝트 정책) |
| 재현성 | 로깅 read-only → 원래 metric 재현 *전제*. Phase 3에서 검증, 불일치 시에만 표 rework |
| GPU | ~3 GPU-h (2×3×1000ep) |
| 페이지 | +1 figure → 8p 초과 악화, fit 작업과 결합 필수 |
| KO 논문 | 미반영(추후 일괄) |
| Fallback | 시간/자원 막히면 리뷰어 차선책: best.pt vs final.pt 증폭 대조(무재학습) — 단 사용자는 재학습 선택 |

## 7. 완료 기준 (Acceptance)
1. 4개 새 scalar가 학습 로그에 기록되고, β=0.1 재학습이 원래 best(77.8/75.1/63.8) 재현.
2. `fig_sd_train`이 "σ붕괴 → grad-norm/adv-std 스파이크 → drift (no-KL), KL이 억제"를 3-seed로 보임.
3. 논문 SD 인과가 상관→동역학 증거로 승격, M2 해소. EN 재컴파일 clean.
4. (결합) 페이지 예산 8p 이내로 재조정.

## 8. 새 세션 핸드오프 체크리스트
- [x] Phase 1 TDD 패치 (nrpo.py ×2, train_nrpo.py ×1) + 테스트 통과 — **2026-06-22 완료**. `tests/test_nrpo.py` 38/38 PASS (신규 9개: `TestNrpoAdvantageReturnStats` 6 + `TestNRPOUpdate` SD-stats 3). `adv_std`는 population std(ddof=0)로 통일(torch unbiased ↔ numpy 불일치 해소).
- [x] Phase 2 무영향 검증 (smoke, eval 곡선 불변) — **2026-06-22 완료**. 20ep smoke: 새 scalar 4종 정상 곡선 + 동일 시드 두 run eval 완전 동일(read-only 확정). seed0 init=0.8441 → 대표 run과 일치.
- [x] **Phase 3 재학습 완료 (2026-06-22).** Run: `2026-06-22_10-49-38_a3b_{kl01,nokl}`. **재현성 게이트 통과**: β=0.1 best 77.83/75.09/63.83 = 원본 77.8/75.1/63.8 → 표 불변. 분석: `docs/a3b-results-analysis.md`, `scripts/analyze_a3b.py`.
  - ⚠️ **핵심 발견(가설 부분 반증)**: KL이 eval drift를 2.65× 완화(0.243→0.092m, 동역학 확인)는 ✅. 그러나 예측한 "grad-norm/adv-std 스파이크를 KL이 억제"는 **미관측**(adv-std 양쪽 평평, grad-norm 양쪽 상승·KL이 더 높음). → SD는 크기 폭발이 아니라 **방향성 drift**, KL은 **복원력**으로 작동. 논문 표현 정정 필요(grad-norm 스파이크 프레임 금지).
- [x] **Phase 4 `fig_sd_train` 생성 완료 (2026-06-22)** — `scripts/make_sd_training_figure.py` → `docs/paper-en/figs/fig_sd_train.pdf`. 정직 2패널: (a) eval drift gap(no-KL 0.24m vs KL 0.09m), (b) grad_norm 양쪽 유사 상승(겹침) → "방향성, 크기 아님". rolling-mean 경계 artifact 절단.
- [x] **Phase 5 논문 반영 완료 (2026-06-22)** — `paper-en` SD §Empirical Evidence에 "Training-time evidence" 문단 + `fig:sd_train` 추가. 재컴파일 clean(10p, undefined 0). **정직 경계 준수**(스파이크 주장 없음, adv_std 평평·grad_norm 유사 명시, KL=복원력). **⚠️ 8p fit은 여전히 미해결**(현재 10p, 최종본에서 별도 처리). **KO 논문 미반영.**
- [ ] CLAUDE.md 갱신, `_workspace/08_reviewer_review.md`의 M2 **부분** closed 표시 (남은 일)
