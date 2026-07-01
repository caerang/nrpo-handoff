# 실험 로그: MAPPO

> **알고리즘**: MAPPO  
> **Run ID**: `N20`  
> **마지막 업데이트**: 2026-06-26 14:07:27

---

## 실험 목적

trend P1 MAPPO ref grid N=20

---

## 설정

| 파라미터 | 값 |
|---------|-----|
| `entropy_coeff` | 0.0 |
| `formation` | grid |
| `graph_type` | grid |
| `k_obs` | 4 |
| `lambda_forward` | 0.0 |
| `n_agents` | 20 |
| `n_critic_epochs` | 30 |
| `n_episodes` | 500 |
| `reward_scale` | 0.1 |

---

## Seed별 결과

### Seed 0 — ❌ FAIL

- 초기 eval: **1.007 m**
- 최종 eval: **0.528 m** → **47.5%** 감소

### Seed 1 — ✅ PASS

- 초기 eval: **1.022 m**
- 최종 eval: **0.458 m** → **55.2%** 감소

### Seed 2 — ✅ PASS

- 초기 eval: **1.035 m**
- 최종 eval: **0.254 m** → **75.4%** 감소

---

## 결과 요약

| Seed | 초기 | 최종 eval | 감소율 | 판정 |
|------|------|---------|--------|------|
| 0 | 1.007m | 0.528m | **47.5%** | ❌ |
| 1 | 1.022m | 0.458m | **55.2%** | ✅ |
| 2 | 1.035m | 0.254m | **75.4%** | ✅ |

**통과: 2/3 seeds**
