# 실험 로그: NRPO

> **알고리즘**: NRPO  
> **Run ID**: `selfep_lv_nokl_s2`  
> **마지막 업데이트**: 2026-06-29 00:37:22

---

## 실험 목적

control_episodeSelf_noKL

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
| `kl_coeff` | 0.0 |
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

### Seed 2 — ✅ PASS

- 초기 eval: **0.871 m**
- 최고 eval: **0.128 m** (ep800) → **85.3%** 감소
- 최종 eval: 0.146 m → 83.3% 감소

---

## 결과 요약

| Seed | 초기 | 최고 eval (ep) | Best 감소율 | 최종 | 판정 |
|------|------|--------------|-----------|------|------|
| 2 | 0.871m | 0.128m (ep800) | **85.3%** | 0.146m | ✅ |

**통과: 1/1 seeds *(진행 중)***
