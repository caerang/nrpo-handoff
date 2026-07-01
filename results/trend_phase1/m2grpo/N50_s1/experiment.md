# 실험 로그: M2GRPO

> **알고리즘**: M2GRPO  
> **Run ID**: `N50_s1`  
> **마지막 업데이트**: 2026-06-26 11:57:40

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

### Seed 1 — ✅ PASS

- 초기 eval: **1.061 m**
- 최종 eval: **0.353 m** → **66.7%** 감소

---

## 결과 요약

| Seed | 초기 | 최종 eval | 감소율 | 판정 |
|------|------|---------|--------|------|
| 1 | 1.061m | 0.353m | **66.7%** | ✅ |

**통과: 1/1 seeds *(진행 중)***
