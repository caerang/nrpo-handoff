# 실험 로그: NRPO

> **알고리즘**: NRPO  
> **Run ID**: `2026-06-25_18-38-15_denom_neighbor`  
> **마지막 업데이트**: 2026-06-25 10:07:46

---

## 실험 목적

denom-swap GPU0

---

## 설정

| 파라미터 | 값 |
|---------|-----|
| `G` | 10 |
| `adv_clip` | 5.0 |
| `entropy_coeff` | 0.0 |
| `graph_type` | full |
| `kl_coeff` | 0.1 |
| `kl_ref_update_interval` | 50 |
| `lambda_forward` | 0.0 |
| `lr` | 0.0003 |
| `lr_decay` | 1.0 |
| `n_agents` | 5 |
| `n_episodes` | 1000 |
| `n_epochs` | 4 |
| `reward_scale` | 0.1 |
| `sigma_ema_decay` | 0.99 |
| `sigma_mode` | neighbor |

---

## Seed별 결과

### Seed 0 — ✅ PASS

- 초기 eval: **0.844 m**
- 최고 eval: **0.228 m** (ep650) → **73.0%** 감소
- 최종 eval: 0.301 m → 64.4% 감소

### Seed 1 — ✅ PASS

- 초기 eval: **0.853 m**
- 최고 eval: **0.234 m** (ep550) → **72.6%** 감소
- 최종 eval: 0.323 m → 62.2% 감소

### Seed 2 — ✅ PASS

- 초기 eval: **0.871 m**
- 최고 eval: **0.314 m** (ep550) → **63.9%** 감소
- 최종 eval: 0.472 m → 45.8% 감소

---

## 결과 요약

| Seed | 초기 | 최고 eval (ep) | Best 감소율 | 최종 | 판정 |
|------|------|--------------|-----------|------|------|
| 0 | 0.844m | 0.228m (ep650) | **73.0%** | 0.301m | ✅ |
| 1 | 0.853m | 0.234m (ep550) | **72.6%** | 0.323m | ✅ |
| 2 | 0.871m | 0.314m (ep550) | **63.9%** | 0.472m | ✅ |

**통과: 3/3 seeds**
