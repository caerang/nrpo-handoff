# 실험 로그: M2GRPO

> **알고리즘**: M2GRPO  
> **Run ID**: `d2_m2`  
> **마지막 업데이트**: 2026-06-29 02:51:49

---

## 실험 목적

dist M2GRPO λ=2.0

---

## 설정

| 파라미터 | 값 |
|---------|-----|
| `G` | 10 |
| `entropy_coeff` | 0.0 |
| `formation` | v |
| `graph_type` | full |
| `k_obs` | None |
| `lambda_disturbance` | 2.0 |
| `lambda_forward` | 0.0 |
| `n_agents` | 5 |
| `n_episodes` | 1000 |
| `n_epochs` | 4 |
| `reward_scale` | 0.1 |

---

## Seed별 결과

### Seed 0 — ✅ PASS

- 초기 eval: **0.844 m**
- 최종 eval: **0.363 m** → **57.0%** 감소

### Seed 1 — ✅ PASS

- 초기 eval: **0.853 m**
- 최종 eval: **0.293 m** → **65.7%** 감소

### Seed 2 — ✅ PASS

- 초기 eval: **0.871 m**
- 최종 eval: **0.347 m** → **60.1%** 감소

---

## 결과 요약

| Seed | 초기 | 최종 eval | 감소율 | 판정 |
|------|------|---------|--------|------|
| 0 | 0.844m | 0.363m | **57.0%** | ✅ |
| 1 | 0.853m | 0.293m | **65.7%** | ✅ |
| 2 | 0.871m | 0.347m | **60.1%** | ✅ |

**통과: 3/3 seeds**
