# 실험 로그: NRPO

> **알고리즘**: NRPO  
> **Run ID**: `N50_s1`  
> **마지막 업데이트**: 2026-06-26 11:44:14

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

### Seed 1 — ❌ FAIL

- 초기 eval: **1.061 m**
- 최고 eval: **0.612 m** (ep1000) → **42.4%** 감소
- 최종 eval: 0.612 m → 42.4% 감소

---

## 결과 요약

| Seed | 초기 | 최고 eval (ep) | Best 감소율 | 최종 | 판정 |
|------|------|--------------|-----------|------|------|
| 1 | 1.061m | 0.612m (ep1000) | **42.4%** | 0.612m | ❌ |

**통과: 0/1 seeds *(진행 중)***
