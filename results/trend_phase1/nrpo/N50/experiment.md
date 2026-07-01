# 실험 로그: NRPO

> **알고리즘**: NRPO  
> **Run ID**: `N50`  
> **마지막 업데이트**: 2026-06-26 04:25:21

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

### Seed 0 — ✅ PASS

- 초기 eval: **1.049 m**
- 최고 eval: **0.312 m** (ep900) → **70.3%** 감소
- 최종 eval: 0.330 m → 68.6% 감소

---

## 결과 요약

| Seed | 초기 | 최고 eval (ep) | Best 감소율 | 최종 | 판정 |
|------|------|--------------|-----------|------|------|
| 0 | 1.049m | 0.312m (ep900) | **70.3%** | 0.330m | ✅ |

**통과: 1/1 seeds *(진행 중)***
