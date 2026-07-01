# 실험 로그: M2GRPO

> **알고리즘**: M2GRPO  
> **Run ID**: `d0_m2`  
> **마지막 업데이트**: 2026-06-29 04:06:38

---

## 실험 목적

dist M2GRPO λ=0.0

---

## 설정

| 파라미터 | 값 |
|---------|-----|
| `G` | 10 |
| `entropy_coeff` | 0.0 |
| `formation` | v |
| `graph_type` | full |
| `k_obs` | None |
| `lambda_disturbance` | 0.0 |
| `lambda_forward` | 0.0 |
| `n_agents` | 5 |
| `n_episodes` | 1000 |
| `n_epochs` | 4 |
| `reward_scale` | 0.1 |

---

## Seed별 결과

### Seed 0 — ✅ PASS

- 초기 eval: **0.844 m**
- 최종 eval: **0.208 m** → **75.3%** 감소

### Seed 1 — ✅ PASS

- 초기 eval: **0.853 m**
- 최종 eval: **0.163 m** → **80.9%** 감소

### Seed 2 — ❌ FAIL

- 초기 eval: **0.871 m**
- 최종 eval: **0.460 m** → **47.1%** 감소

---

## 결과 요약

| Seed | 초기 | 최종 eval | 감소율 | 판정 |
|------|------|---------|--------|------|
| 0 | 0.844m | 0.208m | **75.3%** | ✅ |
| 1 | 0.853m | 0.163m | **80.9%** | ✅ |
| 2 | 0.871m | 0.460m | **47.1%** | ❌ |

**통과: 2/3 seeds**
