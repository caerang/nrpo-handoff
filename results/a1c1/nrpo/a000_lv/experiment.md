# 실험 로그: NRPO

> **알고리즘**: NRPO  
> **Run ID**: `a000_lv`  
> **마지막 업데이트**: 2026-06-28 13:34:18

---

## 실험 목적

A1C1 alpha=0.0 signal=level

---

## 설정

| 파라미터 | 값 |
|---------|-----|
| `G` | 10 |
| `adv_clip` | 5.0 |
| `alpha` | 0.0 |
| `entropy_coeff` | 0.0 |
| `formation` | v |
| `graph_type` | full |
| `k_obs` | None |
| `kl_coeff` | 0.1 |
| `kl_ref_update_interval` | 50 |
| `lambda_forward` | 0.0 |
| `lr` | 0.0003 |
| `lr_decay` | 1.0 |
| `n_agents` | 5 |
| `n_episodes` | 1000 |
| `n_epochs` | 4 |
| `reward_scale` | 0.1 |
| `sigma_ema_decay` | 0.99 |
| `sigma_mode` | global |
| `signal_mode` | level |

---

## Seed별 결과

### Seed 0 — ❌ FAIL

- 초기 eval: **0.844 m**
- 최고 eval: **0.540 m** (ep750) → **36.0%** 감소
- 최종 eval: 0.745 m → 11.7% 감소

### Seed 1 — ✅ PASS

- 초기 eval: **0.853 m**
- 최고 eval: **0.391 m** (ep850) → **54.2%** 감소
- 최종 eval: 0.396 m → 53.6% 감소

### Seed 2 — ❌ FAIL

- 초기 eval: **0.871 m**
- 최고 eval: **0.489 m** (ep900) → **43.9%** 감소
- 최종 eval: 0.499 m → 42.7% 감소

---

## 결과 요약

| Seed | 초기 | 최고 eval (ep) | Best 감소율 | 최종 | 판정 |
|------|------|--------------|-----------|------|------|
| 0 | 0.844m | 0.540m (ep750) | **36.0%** | 0.745m | ❌ |
| 1 | 0.853m | 0.391m (ep850) | **54.2%** | 0.396m | ✅ |
| 2 | 0.871m | 0.489m (ep900) | **43.9%** | 0.499m | ❌ |

**통과: 1/3 seeds**
