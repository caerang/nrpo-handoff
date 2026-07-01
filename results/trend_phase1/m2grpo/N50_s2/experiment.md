# 실험 로그: M2GRPO

> **알고리즘**: M2GRPO  
> **Run ID**: `N50_s2`  
> **마지막 업데이트**: 2026-06-26 15:32:50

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

### Seed 2 — ✅ PASS

- 초기 eval: **1.071 m**
- 최종 eval: **0.262 m** → **75.5%** 감소

---

## 결과 요약

| Seed | 초기 | 최종 eval | 감소율 | 판정 |
|------|------|---------|--------|------|
| 2 | 1.071m | 0.262m | **75.5%** | ✅ |

**통과: 1/1 seeds *(진행 중)***
