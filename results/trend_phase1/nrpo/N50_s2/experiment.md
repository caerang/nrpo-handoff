# 실험 로그: NRPO

> **알고리즘**: NRPO  
> **Run ID**: `N50_s2`  
> **마지막 업데이트**: 2026-06-26 11:50:55

---

## 실험 목적

trend P1 NRPO global+KL grid N=50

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
| `n_agents` | 50 |
| `n_episodes` | 1000 |
| `n_epochs` | 4 |
| `reward_scale` | 0.1 |
| `sigma_ema_decay` | 0.99 |
| `sigma_mode` | global |

---

## Seed별 결과

### Seed 2 — ✅ PASS

- 초기 eval: **1.071 m**
- 최고 eval: **0.403 m** (ep950) → **62.3%** 감소
- 최종 eval: 0.406 m → 62.1% 감소

---

## 결과 요약

| Seed | 초기 | 최고 eval (ep) | Best 감소율 | 최종 | 판정 |
|------|------|--------------|-----------|------|------|
| 2 | 1.071m | 0.403m (ep950) | **62.3%** | 0.406m | ✅ |

**통과: 1/1 seeds *(진행 중)***
