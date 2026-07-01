# 실험 로그: MAPPO

> **알고리즘**: MAPPO  
> **Run ID**: `N50`  
> **마지막 업데이트**: 2026-06-26 01:07:44

---

## 실험 목적

trend P1 MAPPO ref grid N=50

---

## 설정

| 파라미터 | 값 |
|---------|-----|
| `entropy_coeff` | 0.0 |
| `formation` | grid |
| `graph_type` | grid |
| `k_obs` | 4 |
| `lambda_forward` | 0.0 |
| `n_agents` | 50 |
| `n_critic_epochs` | 30 |
| `n_episodes` | 500 |
| `reward_scale` | 0.1 |

---

## Seed별 결과

### Seed 0 — ✅ PASS

- 초기 eval: **1.049 m**
- 최종 eval: **0.234 m** → **77.7%** 감소

### Seed 1 — ❌ FAIL

- 초기 eval: **1.061 m**
- 최종 eval: **0.607 m** → **42.8%** 감소

### Seed 2 — ✅ PASS

- 초기 eval: **1.071 m**
- 최종 eval: **0.357 m** → **66.7%** 감소

---

## 결과 요약

| Seed | 초기 | 최종 eval | 감소율 | 판정 |
|------|------|---------|--------|------|
| 0 | 1.049m | 0.234m | **77.7%** | ✅ |
| 1 | 1.061m | 0.607m | **42.8%** | ❌ |
| 2 | 1.071m | 0.357m | **66.7%** | ✅ |

**통과: 2/3 seeds**
