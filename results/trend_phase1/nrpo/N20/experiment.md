# 실험 로그: NRPO

> **알고리즘**: NRPO  
> **Run ID**: `N20`  
> **마지막 업데이트**: 2026-06-26 13:48:41

---

## 실험 목적

trend P1 NRPO global+KL grid N=20

---

## 설정

| 파라미터 | 값 |
|---------|-----|
| `G` | 10 |
| `adv_clip` | 5.0 |
| `entropy_coeff` | 0.0 |
| `formation` | grid |
| `graph_type` | grid |
| `k_obs` | 4 |
| `kl_coeff` | 0.1 |
| `kl_ref_update_interval` | 50 |
| `lambda_forward` | 0.0 |
| `lr` | 0.0003 |
| `lr_decay` | 1.0 |
| `n_agents` | 20 |
| `n_episodes` | 1000 |
| `n_epochs` | 4 |
| `reward_scale` | 0.1 |
| `sigma_ema_decay` | 0.99 |
| `sigma_mode` | global |

---

## Seed별 결과

### Seed 0 — ✅ PASS

- 초기 eval: **1.007 m**
- 최고 eval: **0.384 m** (ep950) → **61.9%** 감소
- 최종 eval: 0.396 m → 60.7% 감소

### Seed 1 — ✅ PASS

- 초기 eval: **1.022 m**
- 최고 eval: **0.453 m** (ep1000) → **55.7%** 감소
- 최종 eval: 0.453 m → 55.7% 감소

### Seed 2 — ✅ PASS

- 초기 eval: **1.035 m**
- 최고 eval: **0.377 m** (ep1000) → **63.6%** 감소
- 최종 eval: 0.377 m → 63.6% 감소

---

## 결과 요약

| Seed | 초기 | 최고 eval (ep) | Best 감소율 | 최종 | 판정 |
|------|------|--------------|-----------|------|------|
| 0 | 1.007m | 0.384m (ep950) | **61.9%** | 0.396m | ✅ |
| 1 | 1.022m | 0.453m (ep1000) | **55.7%** | 0.453m | ✅ |
| 2 | 1.035m | 0.377m (ep1000) | **63.6%** | 0.377m | ✅ |

**통과: 3/3 seeds**
