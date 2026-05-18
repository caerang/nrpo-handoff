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
| Phase 3 | MAGRPO 어드밴티지 + M²GRPO 구현 | 🔲 예정 |
| Phase 4 | 실험 실행 (3 algorithms × 3 seeds) | 🔲 예정 |
| Phase 5 | 디버깅 | 🔲 필요 시 |
| Phase 6 | 결과 정리 + NRPO 구현 진입 | 🔲 예정 |

세부 완료 기준: `docs/m2grpo-formation-baseline-tasks.md`

---

## 4. 현재 상태 (2026-05-18 기준)

### 완료
- **Docker 환경**: `pytorch/pytorch:2.4.0-cuda12.4-cudnn9-devel` 기반 이미지 빌드 완료.
- **Phase 1 완료 및 검증**: `scripts/verify_env.py` 통과.
- **Phase 2 완료**: MAPPO 3 seeds PASS (50%+ formation error 감소).

### Phase 2 결과 (2026-05-18 확정)

최종 하이퍼파라미터: `--reward_scale 0.1 --n_critic_epochs 30 --entropy_coeff 0.0`

| Seed | Init Error | Final Error | 감소율 |
|------|-----------|-------------|--------|
| 0    | 0.607m    | 0.099m      | 83.6% ✅ |
| 1    | 0.620m    | 0.230m      | 62.9% ✅ |
| 2    | 0.594m    | 0.133m      | 77.7% ✅ |

**수정 이력 (이슈 9–14):**
- 이슈 9: `λ_forward=0.1` 경계 충돌 → `lambda_forward=0.0` (Sanity check 기본값)
- 이슈 10: GAE truncation 처리 → always bootstrap with `next_value`
- 이슈 12: `sample()` clamp 후 log_prob → raw action log_prob 반환
- 이슈 13: 크리틱 발산 → 분리된 옵티마이저(critic lr×3) + n_critic_epochs
- 이슈 14: reward_scale=0.01 SNR 8% → 0.1로 올려 SNR ~42%
  - advantage signal ≈ 0.063/step, critic RMSE scale에 비례하지 않아 SNR 개선

### 다음 할 일: **Phase 3** — MAGRPO 어드밴티지 + M²GRPO 구현

```bash
# Phase 2 재실행 (확인용)
docker compose run --rm swarm-grpo bash -c \
  "for seed in 0 1 2; do python src/train_mappo.py --seed \$seed --n_episodes 500; done"

# 주요 옵션 (현재 기본값)
#   --seed             int    random seed (기본 0)
#   --n_episodes       int    학습 에피소드 수 (기본 500)
#   --log_interval     int    로그 출력 간격 (기본 50)
#   --reward_scale     float  보상 스케일링 (기본 0.1)
#   --entropy_coeff    float  엔트로피 계수 (기본 0.0)
#   --lambda_forward   float  전진 보상 계수 (기본 0.0, Sanity check용)
#   --n_critic_epochs  int    크리틱 전용 epoch 수 (기본 30)
#   --save_dir         str    결과 저장 경로 (기본 results/m2grpo_baseline/mappo)
```

통과 기준: **deterministic eval formation error 50% 이상 감소** (init_eval → final_eval).

결과는 `results/m2grpo_baseline/mappo/seed_{N}/` 아래에 저장된다:
- `learning_curve.png` — episode return + formation error 학습 곡선
- `trajectory.png`    — 학습된 policy의 V-formation trajectory
- `checkpoints/final.pt` — 최종 모델 체크포인트
- `logs/`            — TensorBoard 로그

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

## 9. Phase 2 완료 요약 (참고용)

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
