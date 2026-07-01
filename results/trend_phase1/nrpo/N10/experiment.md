# 실험 로그: NRPO

> **알고리즘**: NRPO  
> **Run ID**: `N10`  
> **마지막 업데이트**: 2026-06-26 03:41:14

---

## 실험 목적

trend P1 NRPO global+KL grid N=10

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
| `n_agents` | 10 |
| `n_episodes` | 1000 |
| `n_epochs` | 4 |
| `reward_scale` | 0.1 |
| `sigma_ema_decay` | 0.99 |
| `sigma_mode` | global |

---

## Seed별 결과

### Seed 0 — ✅ PASS

- 초기 eval: **0.936 m**
- 최고 eval: **0.416 m** (ep1000) → **55.6%** 감소
- 최종 eval: 0.416 m → 55.6% 감소

### Seed 1 — ❌ FAIL

- 초기 eval: **0.957 m**
- 최고 eval: **0.539 m** (ep950) → **43.7%** 감소
- 최종 eval: 0.570 m → 40.4% 감소

### Seed 2 — ✅ PASS

- 초기 eval: **0.969 m**
- 최고 eval: **0.348 m** (ep1000) → **64.1%** 감소
- 최종 eval: 0.348 m → 64.1% 감소

---

## 결과 요약

| Seed | 초기 | 최고 eval (ep) | Best 감소율 | 최종 | 판정 |
|------|------|--------------|-----------|------|------|
| 0 | 0.936m | 0.416m (ep1000) | **55.6%** | 0.416m | ✅ |
| 1 | 0.957m | 0.539m (ep950) | **43.7%** | 0.570m | ❌ |
| 2 | 0.969m | 0.348m (ep1000) | **64.1%** | 0.348m | ✅ |

**통과: 2/3 seeds**
