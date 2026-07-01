# 실험 로그: NRPO

> **알고리즘**: NRPO  
> **Run ID**: `N5`  
> **마지막 업데이트**: 2026-06-26 14:05:55

---

## 실험 목적

trend P1 NRPO global+KL grid N=5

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
| `n_agents` | 5 |
| `n_episodes` | 1000 |
| `n_epochs` | 4 |
| `reward_scale` | 0.1 |
| `sigma_ema_decay` | 0.99 |
| `sigma_mode` | global |

---

## Seed별 결과

### Seed 0 — ❌ FAIL

- 초기 eval: **0.836 m**
- 최고 eval: **0.468 m** (ep800) → **44.1%** 감소
- 최종 eval: 0.476 m → 43.1% 감소

### Seed 1 — ❌ FAIL

- 초기 eval: **0.861 m**
- 최고 eval: **0.485 m** (ep650) → **43.6%** 감소
- 최종 eval: 0.527 m → 38.8% 감소

### Seed 2 — ❌ FAIL

- 초기 eval: **0.879 m**
- 최고 eval: **0.556 m** (ep800) → **36.8%** 감소
- 최종 eval: 0.566 m → 35.6% 감소

---

## 결과 요약

| Seed | 초기 | 최고 eval (ep) | Best 감소율 | 최종 | 판정 |
|------|------|--------------|-----------|------|------|
| 0 | 0.836m | 0.468m (ep800) | **44.1%** | 0.476m | ❌ |
| 1 | 0.861m | 0.485m (ep650) | **43.6%** | 0.527m | ❌ |
| 2 | 0.879m | 0.556m (ep800) | **36.8%** | 0.566m | ❌ |

**통과: 0/3 seeds**
