# 실험 로그: NRPO

> **알고리즘**: NRPO  
> **Run ID**: `a000_imp_s0`  
> **마지막 업데이트**: 2026-06-28 14:32:59

---

## 실험 목적

attrib_rawDelta_noNeighbor

---

## 설정

| 파라미터 | 값 |
|---------|-----|
| `G` | 10 |
| `adv_clip` | 5.0 |
| `alpha` | 0.0 |
| `entropy_coeff` | 0.0 |
| `formation` | v |
| `graph_type` | full |
| `k_obs` | None |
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
| `sigma_mode` | global |
| `signal_mode` | improvement |

---

## Seed별 결과

### Seed 0 — ✅ PASS

- 초기 eval: **0.844 m**
- 최고 eval: **0.105 m** (ep900) → **87.6%** 감소
- 최종 eval: 0.108 m → 87.2% 감소

---

## 결과 요약

| Seed | 초기 | 최고 eval (ep) | Best 감소율 | 최종 | 판정 |
|------|------|--------------|-----------|------|------|
| 0 | 0.844m | 0.105m (ep900) | **87.6%** | 0.108m | ✅ |

**통과: 1/1 seeds *(진행 중)***
