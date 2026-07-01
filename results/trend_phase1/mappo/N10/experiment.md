# 실험 로그: MAPPO

> **알고리즘**: MAPPO  
> **Run ID**: `N10`  
> **마지막 업데이트**: 2026-06-26 14:23:45

---

## 실험 목적

trend P1 MAPPO ref grid N=10

---

## 설정

| 파라미터 | 값 |
|---------|-----|
| `entropy_coeff` | 0.0 |
| `formation` | grid |
| `graph_type` | grid |
| `k_obs` | 4 |
| `lambda_forward` | 0.0 |
| `n_agents` | 10 |
| `n_critic_epochs` | 30 |
| `n_episodes` | 500 |
| `reward_scale` | 0.1 |

---

## Seed별 결과

### Seed 0 — ❌ FAIL

- 초기 eval: **0.936 m**
- 최종 eval: **0.558 m** → **40.4%** 감소

### Seed 1 — ❌ FAIL

- 초기 eval: **0.957 m**
- 최종 eval: **0.528 m** → **44.8%** 감소

### Seed 2 — ❌ FAIL

- 초기 eval: **0.969 m**
- 최종 eval: **0.572 m** → **41.0%** 감소

---

## 결과 요약

| Seed | 초기 | 최종 eval | 감소율 | 판정 |
|------|------|---------|--------|------|
| 0 | 0.936m | 0.558m | **40.4%** | ❌ |
| 1 | 0.957m | 0.528m | **44.8%** | ❌ |
| 2 | 0.969m | 0.572m | **41.0%** | ❌ |

**통과: 0/3 seeds**
