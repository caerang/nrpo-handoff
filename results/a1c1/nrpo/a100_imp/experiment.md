# 실험 로그: NRPO

> **알고리즘**: NRPO  
> **Run ID**: `a100_imp`  
> **마지막 업데이트**: 2026-06-28 12:13:28

---

## 실험 목적

A1C1 alpha=1.0 signal=improvement

---

## 설정

| 파라미터 | 값 |
|---------|-----|
| `G` | 10 |
| `adv_clip` | 5.0 |
| `alpha` | 1.0 |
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
- 최고 eval: **0.132 m** (ep400) → **84.4%** 감소
- 최종 eval: 0.194 m → 77.1% 감소

### Seed 1 — ✅ PASS

- 초기 eval: **0.853 m**
- 최고 eval: **0.117 m** (ep350) → **86.3%** 감소
- 최종 eval: 0.122 m → 85.8% 감소

### Seed 2 — ✅ PASS

- 초기 eval: **0.871 m**
- 최고 eval: **0.124 m** (ep500) → **85.7%** 감소
- 최종 eval: 0.186 m → 78.6% 감소

---

## 결과 요약

| Seed | 초기 | 최고 eval (ep) | Best 감소율 | 최종 | 판정 |
|------|------|--------------|-----------|------|------|
| 0 | 0.844m | 0.132m (ep400) | **84.4%** | 0.194m | ✅ |
| 1 | 0.853m | 0.117m (ep350) | **86.3%** | 0.122m | ✅ |
| 2 | 0.871m | 0.124m (ep500) | **85.7%** | 0.186m | ✅ |

**통과: 3/3 seeds**
