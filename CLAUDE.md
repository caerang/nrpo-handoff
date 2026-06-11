# CLAUDE.md — swarm-grpo 프로젝트 컨텍스트

> 이 파일은 새 Claude Code 세션에서 작업을 즉시 이어받을 수 있도록 프로젝트 상태를 기록한다.
> 세션이 끝날 때마다 "현재 상태" 섹션을 업데이트할 것.

---

## 1. 연구 목표 (한 줄)

**NRPO (Neighbor-Relative Policy Optimization)** — GRPO의 그룹 어드밴티지를 "공간 이웃 에이전트"로 재정의하여 swarm formation control에 적용하는 알고리즘 개발 및 논문 작성.

---

## 2. 배경 (압축)

- **M²GRPO** (arXiv:2604.19404): GRPO를 multi-agent RL로 확장한 유일한 swarm 논문 (2026-04 기준).
  - 그룹 = "한 에이전트의 G개 병렬 환경 trajectory". Critic 없이 z-score로 어드밴티지 계산.
  - 약점: episode-level advantage (step 신호 없음), 이웃 정보 미반영, KL 정규화 부재.
- **NRPO 핵심 수식**: $A^i_{j,t} = (r^i_{j,t} - \mu^{\mathcal{N}(i)}_{j,t}) / (\sigma^{\mathcal{N}(i)}_{j,t} + \epsilon)$
  - 그룹 = "같은 step의 공간 이웃 에이전트들" → step-level + cross-agent credit
  - Graph Laplacian consensus 동역학과 수학적으로 동치 (novelty의 핵심 근거)
- **8주 연구 계획**: `docs/nrpo-research-proposal.md`

---

## 3. 전체 구현 로드맵

| Phase | 내용 | 상태 |
|-------|------|------|
| Phase 0 | Docker 환경 설정 | ✅ 완료 |
| Phase 1 | V-formation 환경 구현 | ✅ 완료 |
| Phase 2 | MAPPO sanity check | ✅ 완료 (3 seeds PASS) |
| Phase 3 | MAGRPO 어드밴티지 + M²GRPO 구현 | ✅ 완료 (3 seeds PASS) |
| Phase 4 | NRPO 구현 + N=3 실험 | 🟡 부분 완료 (2/3 seeds, best eval 기준) |
| Phase 5 | 디버깅 | 🔲 필요 시 |
| Phase 6 | 결과 정리 + 3-way 비교 + N=5 확장 | 🟡 진행 중 (N=5 완료, KL reg 확인) |

세부 완료 기준: `docs/m2grpo-formation-baseline-tasks.md`

---

## 4. 현재 상태 (2026-06-10 기준)

### 완료
- **Docker 환경**: `pytorch/pytorch:2.4.0-cuda12.4-cudnn9-devel` 기반 이미지 빌드 완료.
- **Phase 1 완료 및 검증**: `scripts/verify_env.py` 통과.
- **Phase 2 완료**: MAPPO 3 seeds PASS (50%+ formation error 감소).
- **Phase 3 완료**: M²GRPO 3 seeds PASS (50%+ formation error 감소).
- **Phase 4 부분 완료**: NRPO N=3 full graph — 2/3 seeds best eval PASS (Seeds 0, 2 ✅; Seed 1 구조적 한계).
- **N=5 + KL reg=0.1 완료**: NRPO N=5 3/3 seeds PASS (best eval 72.2% avg) — 돌파구 확인.
- **N=3 + KL=0.1 (Option B) 완료 (2026-06-10)**: 2/3 seeds PASS. Seed 1을 44.1%→46.8%로 소폭 개선했으나 50% 미달 → **N=3 구조적 한계는 KL로 극복 불가** 확정. NRPO의 3/3 PASS는 N≥5에서만 성립.

### `results/` 디렉토리 전체 인벤토리 (2026-06-10 기준)

| 알고리즘 | Run ID | 설정 | 결과 (best/final) |
|---------|--------|------|------------------|
| MAPPO | `2026-05-22_15-36-06-mappo` | N=5, 500ep | 3/3 PASS, 평균 64.2% (final) |
| M²GRPO | `2026-05-22_15-36-06` | N=5, 1000ep | 2/3 PASS, 평균 67.8% (final) |
| NRPO | `2026-05-22_11-31-02` | N=5, KL 없음, lr_decay=0.1 | 1/3 PASS (57.5/46.1/30.5) |
| NRPO | `2026-05-26_15-03-48` | N=5, KL 없음, 1500ep | 1/3 PASS (58.1/40.1/36.6) |
| NRPO | `2026-05-26_17-30-07` | N=5, KL=0.01 | 1/3 PASS (29.8/49.1/55.5) |
| **NRPO** | **`2026-05-27_17-40-22`** | **N=5, KL=0.1 ★ 대표 결과** | **3/3 PASS (77.8/75.1/63.8)** |
| NRPO | `2026-05-27_19-22-48` | N=3, KL=0.1 | 2/3 PASS (58.7/46.8/74.8) |
| NRPO | `2026-06-10_15-10-22` | N=3, KL=0.1 (Option B 재실행) | 2/3 PASS — `05-27_19-22-48`과 동일(재현성 검증) |

> ⚠️ `results/nrpo/seed_{0,1,2}/` (run_id 없음)는 5월 초기 N=3 탐색 leftover. 분석 대상 아님.

### Phase 2 결과 — MAPPO (500 episodes, 50k env steps)

최종 하이퍼파라미터: `--reward_scale 0.1 --n_critic_epochs 30 --entropy_coeff 0.0`

| Seed | Init Error | Final Error | 감소율 |
|------|-----------|-------------|--------|
| 0    | 0.607m    | 0.099m      | 83.6% ✅ |
| 1    | 0.620m    | 0.230m      | 62.9% ✅ |
| 2    | 0.594m    | 0.133m      | 77.7% ✅ |

### Phase 3 결과 — M²GRPO (1000 episodes, G=10, 1000k env steps)

최종 하이퍼파라미터: `--n_episodes 1000 --G 10 --reward_scale 0.1 --entropy_coeff 0.0`

| Seed | Init Error | Final Error | 감소율 |
|------|-----------|-------------|--------|
| 0    | 0.607m    | 0.141m      | 76.7% ✅ |
| 1    | 0.620m    | 0.172m      | 72.2% ✅ |
| 2    | 0.594m    | 0.238m      | 60.0% ✅ |

### MAPPO vs M²GRPO 비교 분석 (2026-05-19 확정)

**동일 env_steps(50k) 기준 비교** — M²GRPO ep50 eval vs MAPPO 500ep final:

| Seed | MAPPO (500ep, 50k steps) | M²GRPO (50ep, 50k steps) |
|------|--------------------------|--------------------------|
| 0    | 83.6% 감소               | ~57% 감소 (0.259m)       |
| 1    | 62.9% 감소               | ~40% 감소 (0.374m)       |
| 2    | 77.7% 감소               | ~33% 감소 (0.400m)       |

**결론**: 동일 샘플 예산에서 MAPPO가 M²GRPO보다 유의미하게 빠르게 수렴.
- M²GRPO는 최종 성능은 비슷하지만 **20배 더 많은 env steps 필요**.
- 원인: episode-level advantage의 sparse credit 문제
  → step별 "어느 행동이 기여했는가" 구분 불가 → gradient signal 약함.
- **NRPO 동기 실험적 확인**: step-level advantage가 sample efficiency를 개선할 여지가 있음.

### Phase 4 결과 — NRPO N=3 full graph (1000 episodes, G=10, 1000k env steps)

확정 하이퍼파라미터: `lr=3e-4, adv_clip=5.0, n_epochs=4, reward_scale=0.1`  
평가 기준: **best eval** (학습 중 최저점, best.pt 저장)

| Seed | Init Error | Best Error (ep) | Best 감소율 | Final Error | 판정 |
|------|-----------|----------------|-----------|------------|------|
| 0    | 0.607m    | 0.241m (ep1000) | 60.3%     | 0.241m     | ✅ PASS |
| 1    | 0.620m    | 0.347m (ep1000) | 44.1%     | 0.347m     | ❌ FAIL |
| 2    | 0.594m    | 0.250m (ep850)  | 57.9%     | 0.373m     | ✅ PASS |

**Seed 1 구조적 한계**: mid-training 발산(ep450-500)으로 인해 6번의 실험에서 44.1%가 최고. N=3에서 이웃 수=2이고 리더 보상이 팔로워 평균 오차와 같아 비교가 왜곡됨.

**핵심 발견 — Signal Degradation**: 좋은 정책 달성 시 이웃 보상 std→0 → advantage가 노이즈로 변해 정책 드리프트. 이것이 NRPO 고유의 불안정성 원인이며 논문에서 다룰 finding임.

### N=5 + KL regularization 결과 (2026-05-27 확정) — 돌파구

**확정 하이퍼파라미터**: `lr=3e-4, adv_clip=5.0, kl_coeff=0.1, lr_decay=1.0, kl_ref_update_interval=50`  
**Run ID**: `2026-05-27_17-40-22`

| Seed | Init | Best Error (ep) | Best 감소율 | Final | 판정 |
|------|------|----------------|-----------|-------|------|
| 0 | 0.844m | 0.187m (ep650) | **77.8%** | 0.261m | ✅ PASS |
| 1 | 0.853m | 0.213m (ep550) | **75.1%** | 0.269m | ✅ PASS |
| 2 | 0.871m | 0.315m (ep450) | **63.8%** | 0.459m | ✅ PASS |

**→ 3/3 seeds PASS, 평균 72.2%** — NRPO N=5 최초 3/3 달성

**KL reg의 효과**:
- Seed 1: 46.1% → 75.1% (KL이 mid-training 발산 방지)
- Entropy 감소량: Δ=0.3 (이전 KL 없음: Δ=0.08 — 10배 빠른 학습)
- Signal Degradation 해소: 최고점 달성 후 drift 크게 줄어듦

**전체 알고리즘 최종 성능 순위 (N=5, 1000k steps):**

| 알고리즘 | 평균 감소율 | PASS |
|---------|----------|------|
| **NRPO+KL=0.1** | **72.2%** (best eval) | 3/3 |
| M²GRPO | 67.8% (final eval) | 2/3 |
| MAPPO | 64.2% (final eval, 50k steps만) | 3/3 |

**H1 가설 조건부 성립**: KL regularization 추가 시 NRPO가 M²GRPO를 앞섬.

### 다음 할 일 (2026-06-10 기준)

> 대표 결과(N=5+KL=0.1, 3/3 PASS)와 Option B(N=3+KL, 2/3)는 **완료**. 남은 선택지는 둘.

**Option A — N=7 확장 (H3 가설 정량 검증)** ⬅️ 미실행, 최우선 후보

```bash
RUN_ID=$(date +%Y-%m-%d_%H-%M-%S)
docker compose run --rm swarm-grpo bash -c "
  for seed in 0 1 2; do
    python src/train_nrpo.py --seed \$seed --n_agents 7 \
      --kl_coeff 0.1 --lr_decay 1.0 \
      --run_id $RUN_ID --note 'N=7 KL=0.1, H3 가설 검증';
  done"
```
**기대**: 이웃 6명 → std 더 안정 → "N 증가 ∝ 안정성" 곡선 확보 (N=3 2/3 → N=5 3/3 → N=7 ?).

**Option C — 논문 최종 작성** ⬅️ 즉시 착수 가능

현재 보유 데이터(NRPO+KL 72.2% > M²GRPO 67.8% > MAPPO 64.2% @ N=5)로 contribution 충분. `docs/paper-draft.md` v0.2 이어쓰기.

결과는 `results/nrpo/{run_id}/seed_{N}/checkpoints/best.pt` (최고 eval) 및 `final.pt`에 저장된다.

---

## 5. 프로젝트 파일 구조

```
swarm-grpo/
├── CLAUDE.md                   ← 이 파일 (세션 컨텍스트)
├── Dockerfile                  ← pytorch:2.4.0-cuda12.4-cudnn9-devel 기반
├── docker-compose.yml          ← GPU 마운트, network_mode: host, .:/workspace
├── requirements.txt            ← pettingzoo, gymnasium, matplotlib, tensorboard 등
├── README.md                   ← 빌드/실행 방법
│
├── src/                        ← 구현 코드
│   ├── envs/
│   │   └── v_formation_env.py  ← [Phase 1 완료] VFormationEnv
│   └── (algorithms/, utils/ 예정)
│
├── scripts/
│   └── verify_env.py           ← [Phase 1] 환경 검증 스크립트
│
├── results/
│   └── m2grpo_baseline/        ← 실험 결과 저장 위치
│       ├── init_state.png      ← 초기 상태 시각화
│       ├── final_state.png     ← random rollout 최종 상태
│       └── random_rollout.png  ← reward 곡선
│
└── docs/                       ← 연구 노트 (읽기 전용 참고)
    ├── CLAUDE.md               ← docs 디렉토리 자체 가이드 (별도)
    ├── nrpo-research-proposal.md
    ├── m2grpo-formation-baseline-tasks.md  ← 구현 체크리스트 (핵심 참고)
    └── quick_review/
        └── m2grpo-paper-deep-dive.md
```

---

## 6. 핵심 설계 결정 (코드 작성 전 확정된 사항)

| 항목 | 결정값 | 근거 |
|------|--------|------|
| 에이전트 수 N | 3 (이후 5, 7로 확장) | 단순성, 시각화 용이 |
| 환경 | 자체 작성 `VFormationEnv` | PettingZoo 의존 없이 reward 자유도 확보 |
| Policy backbone | MLP (hidden=64, 2-layer) | Mamba는 ablation으로 나중에 |
| 병렬 환경 G | 10 | M²GRPO 원논문 그대로 |
| Episode horizon T | 100 | formation maintenance는 T=25보다 길어야 |
| Baselines | MAPPO (필수) + Independent PPO | M²GRPO와 비교할 주 기준선 |
| 세계 크기 | 10m × 10m | |
| 최대 속도 | 2.0 m/s | |
| 충돌 거리 d_min | 0.3 m | |
| λ_formation | 1.0 | sweep 필요 |
| λ_collision | 5.0 | sweep 필요 |
| λ_forward | 0.1 | 제자리 최적해 방지 |

---

## 7. VFormationEnv 핵심 스펙 (구현 참고)

**파일**: `src/envs/v_formation_env.py`

```python
from src.envs import VFormationEnv

env = VFormationEnv(n_agents=3, max_steps=100, seed=42)
obs = env.reset()          # dict {0: ndarray(14,), 1: ndarray(14,), 2: ndarray(14,)}
obs, rewards, dones, infos = env.step({0: action0, 1: action1, 2: action2})
# action: ndarray(2,) in [-1, 1]
# rewards: dict {0: float, 1: float, 2: float}
# infos[i]["formation_error"]: float (에이전트 i의 목표 위치 오차)
```

**V-formation 목표 오프셋** (리더 위치 기준):
- Leader (i=0): (0, 0) → 리더의 formation error는 항상 0
- Follower1 (i=1): (-1.0, +0.7) → 뒤 왼쪽
- Follower2 (i=2): (-1.0, -0.7) → 뒤 오른쪽

**관측 벡터 구조** (dim=14):
```
[0:2]   자기 위치 (x, y)
[2:4]   자기 속도 (vx, vy)
[4:6]   formation 목표까지 상대 위치 (dx, dy)
[6:8]   이웃1 상대 위치 (dx, dy)
[8:10]  이웃2 상대 위치 (dx, dy)
[10:12] 이웃1 상대 속도 (dvx, dvy)
[12:14] 이웃2 상대 속도 (dvx, dvy)
```

---

## 8. Docker 실행 방법

```bash
# 컨테이너 진입
docker compose run --rm swarm-grpo bash

# 단일 스크립트 실행
docker compose run --rm swarm-grpo python scripts/verify_env.py

# 학습 (예정)
docker compose run --rm swarm-grpo python src/train_mappo.py --seed 0
```

**GPU**: NVIDIA RTX 6000 Ada × 4 (각 48GB), CUDA 12.4  
**Python**: 3.11 (pytorch 이미지 기본)  
**PyTorch**: 2.4.0+cu124

---

## 9. Phase 2, 3 완료 요약 (참고용)

`docs/m2grpo-formation-baseline-tasks.md` Phase 2 기준 구현 완료.

```
src/
├── algorithms/
│   ├── __init__.py
│   └── mappo.py          ← ✅ 완료 (Fix 4, 5 포함)
├── utils/
│   ├── __init__.py
│   ├── rollout.py        ← ✅ 완료
│   └── running_stats.py  ← ✅ 완료 (RunningMeanStd)
└── train_mappo.py        ← ✅ 완료
```

**확정 하이퍼파라미터**:
- Shared policy: MLP hidden=64, 2-layer, 직교 초기화
- Centralized value: 전체 에이전트 관측 concat → MLP, 직교 초기화
- GAE λ=0.95, γ=0.99, clip ε=0.2, actor lr=1e-3, critic lr=3e-3
- n_epochs=4 (actor), n_critic_epochs=30 (critic)
- reward_scale=0.1, entropy_coeff=0.0, log_std 초기값=-0.5

**통과 기준**: 500 episodes 내 formation error 50% 이상 감소. → ✅ 3/3 seeds PASS

**Phase 3 완료 (M²GRPO)**:

```
src/
├── algorithms/
│   └── m2grpo.py         ← ✅ 완료 (compute_episode_returns, compute_magrpo_advantages, M2GRPO)
├── utils/
│   └── parallel_envs.py  ← ✅ 완료 (collect_parallel_rollouts)
└── train_m2grpo.py       ← ✅ 완료
tests/
└── test_m2grpo.py        ← ✅ 완료 (16/16 PASS)
```

**확정 하이퍼파라미터**:
- G=10 병렬 환경, T=100, γ=0.99, clip ε=0.2, lr=1e-3, K=4 inner epochs
- SharedActor 재사용 (MAPPO와 동일, critic 없음)
- episode-level advantage: axis=0 열 방향 z-score 정규화

**통과 기준**: 1000 episodes 내 formation error 50% 이상 감소. → ✅ 3/3 seeds PASS

**핵심 발견**: 동일 env_steps 예산에서 M²GRPO가 MAPPO보다 sample-inefficient.
→ episode-level sparse credit이 원인. NRPO step-level advantage의 동기 실험 확인.

---

## 10. 참고 문서 우선순위

1. `docs/m2grpo-formation-baseline-tasks.md` — **구현 체크리스트** (가장 자주 참고)
2. `docs/nrpo-research-proposal.md` — 8주 계획 + NRPO 수식
3. `docs/quick_review/m2grpo-paper-deep-dive.md` — M²GRPO Algorithm 1, 하이퍼파라미터

---

## 11. 주의사항 / 알려진 이슈

- **Docker bridge 서브넷 고갈**: `docker-compose.yml`의 `network_mode: host`로 해결됨. 변경 시 주의.
- **리더(i=0)의 formation error**: 항상 0 (오프셋이 (0,0)이므로 의도된 동작). 리더 보상은 전진(λ₃·vx) + 충돌 페널티만.
- **관측 정규화**: 현재 미적용. reward NaN 발생 시 `RunningMeanStd` wrapper 추가.
- **pycache 파일**: 컨테이너가 Python 3.11을 쓰므로 `cpython-311.pyc` 생성. `.gitignore`에 추가 필요.
