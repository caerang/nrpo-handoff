# 실험 현황 및 기대 결과 정리

> **작성 기준**: 2026-05-18  
> **목적**: 지금 무엇을 실험하고 있고, 각 단계에서 무엇을 기대하는지를 한눈에 파악한다.

---

## 1. 전체 실험 흐름 (Big Picture)

```
Phase 2 (현재)          Phase 3               Phase 4               Phase 6+
MAPPO Sanity Check  →  M²GRPO 구현  →  3 algorithms 비교  →  NRPO 구현 및 본 실험
      ↓ 통과해야만 진행
  "환경이 학습 가능한가?"
```

**불변 원칙**: Phase 2를 통과하지 못하면 Phase 3으로 넘어가지 않는다. 환경 설계가 틀렸다면 이후 모든 실험이 무의미해지기 때문이다.

---

## 2. 지금 하고 있는 실험 — Phase 2: MAPPO Sanity Check

### 실험 목적

NRPO나 M²GRPO를 구현하기 전에, **환경 자체가 학습 가능한지 확인**한다. MAPPO는 잘 검증된 알고리즘이므로, MAPPO가 V-formation을 학습하지 못하면 알고리즘 문제가 아닌 **환경 설계 문제**다.

### 실험 설정

| 항목 | 값 |
|------|-----|
| 알고리즘 | MAPPO (Centralized Critic + Decentralized Actor) |
| 환경 | `VFormationEnv` (자체 작성, N=3) |
| 에피소드 수 | 500 |
| Seed 수 | 3 (seed 0, 1, 2) |
| Policy | MLP hidden=64, 2-layer |
| Critic | 전체 에이전트 관측 concat → MLP |
| GAE λ | 0.95 |
| γ | 0.99 |
| clip ε | 0.2 |
| lr | 1e-3 |
| PPO inner epochs K | 10 |

### 현재 상태: 1차 실험 실패 → 버그 수정 완료 → 재실험 대기

1차 실험에서 학습 곡선이 하강하지 않았다. 두 가지 버그를 발견해 수정했다:

| 이슈 | 원인 | 수정 내용 |
|------|------|----------|
| **이슈 9 (주원인)** | `λ_forward=0.1`이 모든 에이전트를 +x 경계로 달리게 만듦 → 15~35 step 내 경계 충돌 → follower 목표 도달 불가 → formation error 단조 증가 | `--lambda_forward` 인수 추가, sanity check 기본값 `0.0`으로 변경 |
| **이슈 10 (2차)** | GAE에서 max_steps 도달(truncation)을 terminal로 처리 → `next_v=0` 사용 → 마지막 step advantage가 `γ * next_value`만큼 편향 | `if dones[t]` 블록 제거 → 항상 `next_value`로 bootstrap |

### 재실험 명령어

```bash
# seed 0 단독 (약 3분, 결과 먼저 확인)
docker compose run --rm swarm-grpo python src/train_mappo.py --seed 0 --n_episodes 500

# 3 seeds 순차 (약 9분)
docker compose run --rm swarm-grpo bash -c \
  "for seed in 0 1 2; do python src/train_mappo.py --seed \$seed --n_episodes 500; done"
```

---

## 3. Phase 2에서 기대하는 결과

### 통과 기준 (정량)

> **deterministic eval formation error가 500 episodes 내 50% 이상 감소**

| 지표 | 기대값 |
|------|--------|
| formation error 감소율 | ≥ 50% (init_eval → final_eval) |
| 학습 곡선 추세 | 단조 하강 (±noise 허용) |
| trajectory 시각화 | V자 대형이 시각적으로 보임 |
| NaN 발생 | 없음 |

### 통과 기준 (정성)

- Leader가 +x 방향으로 이동하면서 Follower 1, 2가 뒤 대각선 위치를 유지
- 충돌 없이 에피소드를 완주

### 실패 시 대응

| 증상 | 해석 | 대응 |
|------|------|------|
| 학습 곡선 flat | reward 설계 또는 하이퍼파라미터 문제 | λ 조정 또는 lr 변경 |
| formation error 증가 | 이슈 9/10 수정이 불완전 | devlog 재점검 |
| NaN 발생 | 수치 불안정 | 관측 정규화(`RunningMeanStd`) 추가 |

---

## 4. 이후 실험 계획과 각 단계 기대 결과

### Phase 3 — M²GRPO 구현 (Phase 2 통과 후)

**무엇을 하나**: Critic 없이 G=10개 병렬 환경의 episodic return을 z-score 정규화해 어드밴티지로 사용.

$$A^i_j = \frac{R^i_j - \bar{R}^i}{\mathrm{Std}_i(R) + \epsilon}$$

**기대 결과**:

| 기대 수준 | 해석 |
|-----------|------|
| M²GRPO ≈ MAPPO (±10%) | **정상**. MAGRPO advantage 자체는 formation에서 큰 차이 없음 — M²GRPO를 baseline으로 확정하고 NRPO로 진행 |
| M²GRPO < MAPPO (>10%) | 구현 버그 의심. 확인 후 → NRPO에서 이 약점을 논문의 motivation으로 활용 |
| M²GRPO > MAPPO (>10%) | 좋은 결과. episode-level group advantage도 효과 있음 → NRPO에서 추가 개선 가능성 |

### Phase 4 — 3 algorithms × 3 seeds 비교

**무엇을 하나**: MAPPO / M²GRPO / Independent PPO를 같은 환경·조건에서 비교.

**기대 결과**:

```
성능 예상 순서: MAPPO ≥ M²GRPO >> Independent PPO
```

- Independent PPO가 lower bound 역할 — 이보다 나쁘면 구현 버그
- MAPPO와 M²GRPO의 차이가 크지 않을 것 — M²GRPO의 group은 cross-agent credit을 분리하지 못하기 때문 (NRPO의 motivation)

### Phase 6+ — NRPO 본 실험

**무엇을 하나**: neighbor average를 step-level baseline으로 쓰는 NRPO 구현 및 검증.

**검증할 가설 3개** (`nrpo-research-proposal.md` §6 참조):

| 가설 | 검증 방법 | 기대 결과 |
|------|-----------|-----------|
| **H1**: 이웃 baseline이 self-baseline보다 sample efficient | N=3,5,7에서 학습 곡선 비교, X% 성공률 도달 sample 수 | NRPO가 M²GRPO 대비 30%+ 빠른 수렴 |
| **H2**: Step-level이 episode-level보다 long-horizon에서 유리 | T=50, 100, 200에서 비교 | T가 길수록 NRPO 우위 뚜렷 |
| **H3**: Fiedler value와 학습 속도 양의 상관 | 다양한 그래프 토폴로지에서 학습 속도 측정 | connectivity 높을수록 빠른 수렴 |

**시나리오별 기대**:

| 시나리오 | 확률 | 결과 | 대응 |
|----------|------|------|------|
| Best case | ~30% | NRPO가 M²GRPO 대비 sample efficiency 30%+ 개선, OOD 우위 | 정식 conference paper (ICRA/IROS/AAMAS) |
| Mid case | ~50% | 비슷한 성능 + 큰 N에서 NRPO 우위 + 더 안정적인 학습 곡선 | Workshop paper 또는 RAL letter |
| Worst case | ~20% | 의미 있는 우위 없음 | Plan B: benchmark paper로 재포지셔닝 |

---

## 5. 현재 위치 요약

```
[완료] Phase 0: Docker 환경
[완료] Phase 1: VFormationEnv 구현 + verify_env.py 통과
[대기] Phase 2: MAPPO 재실험 ← 지금 여기
[ 예정] Phase 3: M²GRPO 구현
[ 예정] Phase 4: 3 algorithms 비교
[ 예정] Phase 6+: NRPO 본 실험
```

**당장 해야 할 것**: `docker compose run --rm swarm-grpo python src/train_mappo.py --seed 0 --n_episodes 500` 실행 후 learning_curve.png로 하강 추세 확인.

---

## 다음 단계

- `docs/m2grpo-formation-baseline-tasks.md` — 각 Phase 세부 구현 체크리스트
- `docs/nrpo-research-proposal.md` — 8주 계획 전체 및 가설 H1-H3 상세
- `docs/devlog-phase2-mappo.md` — Phase 2 버그 수정 내역 (이슈 1-10)
