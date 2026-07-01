# 실험 로그: NRPO

> **알고리즘**: NRPO  
> **Run ID**: `selfep_lv_s0`  
> **마지막 업데이트**: 2026-06-28 23:55:45

---

## 실험 목적

control_episodeSelf_KLmatched

---

## 설정

| 파라미터 | 값 |
|---------|-----|
| `G` | 10 |
| `adv_clip` | 5.0 |
| `alpha` | 1.0 |
| `baseline` | self |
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
| `self_level` | episode |
| `sigma_ema_decay` | 0.99 |
| `sigma_mode` | neighbor |
| `signal_mode` | level |

---

## Seed별 결과

### Seed 0 — ✅ PASS

- 초기 eval: **0.844 m**
- 최고 eval: **0.115 m** (ep1000) → **86.4%** 감소
- 최종 eval: 0.115 m → 86.4% 감소

---

## 결과 요약

| Seed | 초기 | 최고 eval (ep) | Best 감소율 | 최종 | 판정 |
|------|------|--------------|-----------|------|------|
| 0 | 0.844m | 0.115m (ep1000) | **86.4%** | 0.115m | ✅ |

**통과: 1/1 seeds *(진행 중)***
