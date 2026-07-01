# 실험 로그: MAPPO

> **알고리즘**: MAPPO  
> **Run ID**: `N5`  
> **마지막 업데이트**: 2026-06-26 14:30:52

---

## 실험 목적

trend P1 MAPPO ref grid N=5

---

## 설정

| 파라미터 | 값 |
|---------|-----|
| `entropy_coeff` | 0.0 |
| `formation` | grid |
| `graph_type` | grid |
| `k_obs` | 4 |
| `lambda_forward` | 0.0 |
| `n_agents` | 5 |
| `n_critic_epochs` | 30 |
| `n_episodes` | 500 |
| `reward_scale` | 0.1 |

---

## Seed별 결과

### Seed 0 — ❌ FAIL

- 초기 eval: **0.836 m**
- 최종 eval: **0.766 m** → **8.4%** 감소

### Seed 1 — ❌ FAIL

- 초기 eval: **0.861 m**
- 최종 eval: **0.854 m** → **0.8%** 감소

### Seed 2 — ❌ FAIL

- 초기 eval: **0.879 m**
- 최종 eval: **0.669 m** → **23.9%** 감소

---

## 결과 요약

| Seed | 초기 | 최종 eval | 감소율 | 판정 |
|------|------|---------|--------|------|
| 0 | 0.836m | 0.766m | **8.4%** | ❌ |
| 1 | 0.861m | 0.854m | **0.8%** | ❌ |
| 2 | 0.879m | 0.669m | **23.9%** | ❌ |

**통과: 0/3 seeds**
