# Option A 실험 계획서 — NRPO N=7 확장 (이웃 수 ↔ 안정성 scaling)

> **작성일**: 2026-06-11 (2026-06-11 재라벨: spectral H3 프레이밍 제거)
> **선행 결과**: NRPO N=5 + KL=0.1 → 3/3 PASS (72.2% best avg, `results/nrpo/2026-05-27_17-40-22`)
> **목적**: 이웃 수(neighbor count)를 6명으로 늘려 **(1) Signal Degradation 완화 여부**와 **(2) "team size(N) ↑ → std 안정성 ↑ → 성능/안정성 ↑" 곡선의 세 번째 데이터 포인트**를 확보한다.
>
> ⚠️ **이 실험은 spectral H3(Fiedler value ↔ 학습)를 검증하지 않는다.** 그 이유는 §2에 정리하며, 순수 spectral 검증은 **별도 계획서 `docs/h3-spectral-topology-experiment-plan.md` (Track 2)**에서 다룬다.

---

## 1. 동기 (한 줄)

N=3(이웃 2명) → 2/3 PASS, N=5(이웃 4명) → 3/3 PASS. **N=7(이웃 6명)**에서 안정성·성능이 더 올라가는지(또는 포화되는지) 확인하여, NRPO의 방어 가능한 핵심 주장 — **"이웃 수가 advantage의 $\sigma^{\mathcal N(i)}$ 붕괴를 막아 신호 안정성을 결정한다"** — 를 곡선으로 뒷받침한다.

---

## 2. 무엇을 측정하고, 무엇을 측정하지 않는가

### 2.1 측정하는 것: neighbor-count / std-stability scaling

NRPO advantage는 $A^i_{j,t} = (r^i_{j,t} - \mu^{\mathcal N(i)}_{j,t}) / (\sigma^{\mathcal N(i)}_{j,t} + \epsilon)$ 이다. 이웃 수가 적으면 좋은 정책 도달 시 $\sigma^{\mathcal N(i)} \to 0$ → advantage가 노이즈로 폭발(**Signal Degradation**). 이웃 수가 많을수록 $\sigma$가 덜 붕괴 → 신호 안정. 이 메커니즘은 N=3→N=5 데이터가 이미 지지하며, N=7은 곡선의 세 번째 점이다.

### 2.2 측정하지 **않는** 것: spectral H3 — 그리고 왜 불가능한가

이웃 그래프가 full graph(완전그래프 $K_N$)일 때 Fiedler value는 Laplacian 종류에 따라 **N의 일대일 함수**다:

| 그래프 | $\lambda_2(L)$ (조합) | $\lambda_2(L_{rw})$ (정규화, NRPO 실제 연산자) |
|--------|----------------------|-----------------------------------------------|
| $K_3$ | 3 | $3/2 = 1.50$ |
| $K_5$ | 5 | $5/4 = 1.25$ |
| $K_7$ | 7 | $7/6 \approx 1.17$ |
| 방향 | N과 함께 ↑ | N과 함께 ↓ (1로 수렴) |

→ full graph만 쓰면 **"Fiedler value"는 N을 다른 이름으로 부른 것**일 뿐이다. N을 키우면 ① 연결성(λ₂) ② 이웃 수(std 안정) ③ task 난이도(팔로워가 더 멀리)·obs_dim 이 **N에 묶여 한 덩어리로 변동**하므로, λ₂의 효과를 분리할 수 없다. 따라서 N-scaling으로 spectral 가설을 시험하는 것은 **원리적으로 불가능**하다 (데이터 품질과 무관).

> **결론**: 본 실험의 결과를 "Fiedler value가 학습을 예측한다"고 해석/서술하지 않는다. 대신 "team size / 이웃 수 증가가 안정성을 견인한다"는 **메커니즘 주장**으로만 사용한다. spectral 분리는 Track 2 참조.

---

## 3. 실험 설정

### 3.1 N=7 V-formation 기하

`_build_formation_offsets(7)` 자동 생성 (코드 수정 불필요):

| 에이전트 | 오프셋 (리더 기준) | 비고 |
|---------|-------------------|------|
| Leader (0) | (0, 0) | formation error 항상 0 |
| F1 / F2 | (−1, +0.7) / (−1, −0.7) | pair 1 |
| F3 / F4 | (−2, +1.4) / (−2, −1.4) | pair 2 |
| **F5 / F6** | **(−3, +2.1) / (−3, −2.1)** | **pair 3 (신규)** |

- `obs_dim = 6 + 2·(N−1) + 2·(N−1) = 6 + 12 + 12 = **30**` (N=5는 22)
- 이웃 그래프: `graph_type='full'` → 이웃 6명 (`make_neighbor_graph(7,'full')` 검증됨)
- 예상 초기 formation error: **~1.0–1.1m** (N=3 0.607 → N=5 0.853 외삽 — **검증 필요**, 첫 eval 로그 확인)

### 3.2 하이퍼파라미터 — N=5+KL=0.1 확정 설정 그대로 (단일 변수 N만 변경)

| 파라미터 | 값 | | 파라미터 | 값 |
|---------|-----|-|---------|-----|
| `n_agents` | **7** ← 유일 변경 | | `G` | 10 |
| `kl_coeff` | 0.1 | | `n_episodes` | 1000 |
| `kl_ref_update_interval` | 50 | | `n_epochs` | 4 |
| `lr` | 3e-4 | | `reward_scale` | 0.1 |
| `lr_decay` | 1.0 | | `entropy_coeff` | 0.0 |
| `adv_clip` | 5.0 | | `lambda_forward` | 0.0 |
| `graph_type` | full | | seeds | 0, 1, 2 |

---

## 4. 실행 명령

```bash
RUN_ID=$(date +%Y-%m-%d_%H-%M-%S)
docker compose run --rm swarm-grpo bash -c "
  for seed in 0 1 2; do
    python src/train_nrpo.py --seed \$seed --n_agents 7 \
      --kl_coeff 0.1 --lr_decay 1.0 \
      --run_id $RUN_ID --note 'Option A: N=7 KL=0.1, neighbor-count scaling';
  done"
```

- 결과: `results/nrpo/<RUN_ID>/seed_{0,1,2}/checkpoints/{best,final}.pt`
- 자동 산출물: `experiment.md`, `experiment_results.json`, seed별 `learning_curve.png` / `trajectory.png`
- 예상 소요: ~40–60분/seed → 3 seeds 순차 **~2–3시간** (검증 필요)

---

## 5. 성공 기준 및 측정 지표

### 5.1 PASS 기준 (기존과 동일)

- **개별 seed**: best eval formation error 초기 대비 **≥50% 감소** → PASS
- **실험 전체**: **3/3 PASS** 목표 (N=5 수준 유지 또는 상회)

### 5.2 안정성 메커니즘 분석 지표 (seed 평균)

| 지표 | 측정 위치 | 해석 |
|------|----------|------|
| best 감소율 (%) | `experiment_results.json` | scaling 곡선 y축 |
| best 도달 episode | 〃 | 수렴 속도 |
| 드리프트 = best − final (%) | 〃 | 안정성 (작을수록 안정) |
| 이웃 reward std 추이 | TensorBoard `logs/` | **Signal Degradation 직접 관측** — 핵심. N↑ → std 덜 붕괴 예상 |
| entropy 변화량 Δ | TensorBoard | KL 정규화 효과 (N=5: Δ≈0.3) |

### 5.3 neighbor-count scaling 종합표 (실험 후 채운다)

| N | 이웃 수 | best avg | best 도달 ep avg | PASS | 드리프트 |
|---|--------|----------|------------------|------|---------|
| 3 | 2 | 60.1% | — | 2/3 | 큼 |
| 5 | 4 | 72.2% | ~550 | 3/3 | 중 |
| **7** | **6** | **?** | **?** | **?** | **?** |

> ⚠️ "λ₂" 열은 의도적으로 제외 — §2.2에 따라 full graph에서 λ₂는 N의 재라벨이라 독립 축이 아니다.

---

## 6. 예상 결과 시나리오 및 해석 (spectral 아닌 메커니즘 관점)

| 시나리오 | 관측 | 안정성 메커니즘 해석 |
|---------|------|---------------------|
| **A. 단조 개선** | best avg > 72%, 3/3, 드리프트↓ | 이웃 수↑가 std 안정 견인 — Signal Degradation 메커니즘 강한 지지 |
| **B. 포화** | best avg ≈ 72%, 3/3, 큰 변화 없음 | N=5에서 이미 std 충분 안정 → "N≥5에서 안정" 충분조건 |
| **C. 하락/불안정** | best avg < 72% 또는 일부 FAIL | task 난이도(pair 3)·obs_dim↑가 이웃 수 이득 상쇄 → 난이도 교란 부각 |

→ 어떤 시나리오든 메커니즘 분석이 가능. spectral 해석은 부여하지 않는다.

---

## 7. 리스크 및 대응

| 리스크 | 징후 | 대응 |
|--------|------|------|
| 1000ep 내 미수렴 (난이도↑) | best가 ep1000에서 갱신 중 | `n_episodes=1500` 재실행 |
| Seed별 발산 | final ≫ best, entropy 급감 | `kl_coeff=0.2` 1-seed 빠른 ablation |
| 시간 초과 (>3h) | — | seed 순차 실행(현재 명령 그대로) |
| 초기 오차 추정 빗나감 | 첫 eval 로그 확인 | PASS는 상대 감소율 기준 → 영향 없음 |

---

## 8. 작업 체크리스트

- [ ] N=7 학습 3 seeds 실행 (§4)
- [ ] `experiment.md` / `experiment_results.json` 생성 확인
- [ ] §5.3 scaling 종합표 채우기
- [ ] §6 시나리오 판정 → `docs/phase-4-experiments-log.md` §3.3 표에 N=7 행 추가
- [ ] PASS 결과를 `CLAUDE.md` §4 인벤토리 표 업데이트
- [ ] **서술 시 spectral/Fiedler 언어 사용 금지** — "neighbor-count / team-size scaling"으로만 기술

---

## 9. 다음 단계

- **N=7 결과 확정 후**: neighbor-count scaling 곡선을 `docs/paper-draft.md` 실증 figure로 편입 (Signal Degradation 절의 보강 증거).
- **spectral H3를 정식 주장하려면**: `docs/h3-spectral-topology-experiment-plan.md` (Track 2) 실행 — 고정 N, topology만 변화시켜 λ₂를 N·이웃 수·난이도에서 분리.
- **N=7도 3/3이면**: Option C(논문 최종 작성)로 전환.
