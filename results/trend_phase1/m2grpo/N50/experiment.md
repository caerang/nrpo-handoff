# 실험 로그: M2GRPO

> **알고리즘**: M2GRPO  
> **Run ID**: `N50`  
> **마지막 업데이트**: 2026-06-26 04:18:22

---

## 실험 목적

trend P1 M2GRPO grid N=50

---

## 설정

| 파라미터 | 값 |
|---------|-----|
| `G` | 10 |
| `entropy_coeff` | 0.0 |
| `formation` | grid |
| `graph_type` | grid |
| `k_obs` | 4 |
| `lambda_forward` | 0.0 |
| `n_agents` | 50 |
| `n_episodes` | 1000 |
| `n_epochs` | 4 |
| `reward_scale` | 0.1 |

---

## Seed별 결과

### Seed 0 — ✅ PASS

- 초기 eval: **1.049 m**
- 최종 eval: **0.222 m** → **78.8%** 감소

---

## 결과 요약

| Seed | 초기 | 최종 eval | 감소율 | 판정 |
|------|------|---------|--------|------|
| 0 | 1.049m | 0.222m | **78.8%** | ✅ |

**통과: 1/1 seeds *(진행 중)***
