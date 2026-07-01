# 실험 로그: NRPO

> **알고리즘**: NRPO  
> **Run ID**: `a075_lv`  
> **마지막 업데이트**: 2026-06-28 12:13:41

---

## 실험 목적

A1C1 alpha=0.75 signal=level

---

## 설정

| 파라미터 | 값 |
|---------|-----|
| `G` | 10 |
| `adv_clip` | 5.0 |
| `alpha` | 0.75 |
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
| `signal_mode` | level |

---

## Seed별 결과

### Seed 0 — ✅ PASS

- 초기 eval: **0.844 m**
- 최고 eval: **0.199 m** (ep1000) → **76.4%** 감소
- 최종 eval: 0.199 m → 76.4% 감소

### Seed 1 — ✅ PASS

- 초기 eval: **0.853 m**
- 최고 eval: **0.242 m** (ep950) → **71.6%** 감소
- 최종 eval: 0.264 m → 69.1% 감소

### Seed 2 — ✅ PASS

- 초기 eval: **0.871 m**
- 최고 eval: **0.356 m** (ep1000) → **59.1%** 감소
- 최종 eval: 0.356 m → 59.1% 감소

---

## 결과 요약

| Seed | 초기 | 최고 eval (ep) | Best 감소율 | 최종 | 판정 |
|------|------|--------------|-----------|------|------|
| 0 | 0.844m | 0.199m (ep1000) | **76.4%** | 0.199m | ✅ |
| 1 | 0.853m | 0.242m (ep950) | **71.6%** | 0.264m | ✅ |
| 2 | 0.871m | 0.356m (ep1000) | **59.1%** | 0.356m | ✅ |

**통과: 3/3 seeds**
