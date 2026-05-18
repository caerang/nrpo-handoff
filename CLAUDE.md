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
| Phase 2 | MAPPO sanity check | 🔄 디버깅 중 (Fix 1~5 수정 완료, 재실험 필요) |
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
- **Phase 2 T2.1**: ✅ MAPPO 구현 완료 (`src/algorithms/mappo.py`, `src/train_mappo.py`).
- **Phase 2 T2.2 실험 완료 (3 seeds) → ❌ FAIL — 원인 분석 및 수정 완료**.

### Phase 2 실패 원인 및 수정 (2026-05-18)

`docs/devlog-phase2-mappo.md` 이슈 9, 10 참조.

**이슈 9 (주원인)**: `λ_forward=0.1`이 모든 에이전트를 +x 경계로 달리게 함.
  - 15~35 스텝 내 x=5 경계 충돌 → 팔로워 목표(x=4) 도달 불가 → error 단조 증가.
  - **수정**: `--lambda_forward` 인수 추가, **Sanity check 기본값 0.0**.

**이슈 10 (2차)**: GAE에서 max_steps 도달(truncation)을 terminal로 처리해 `next_v=0` 사용.
  - 마지막 스텝 advantage가 `gamma * next_value`만큼 편향됨.
  - **수정**: `if dones[t]` 블록 제거 → `next_value`로 항상 bootstrap.

**이슈 12 (4차)**: `sample()`에서 clamp 후 log_prob 계산 → importance ratio 편향.
  - σ=0.61일 때 ~10% action이 ±1 boundary에 걸려 log_prob(clamped) ≠ log_prob(raw).
  - **수정**: sample()에서 clamp 제거, raw action의 log_prob 반환. env가 clipping 처리.

**이슈 13 (5차)**: 크리틱 학습 부족 → ep50 loss=0.056 → ep100 loss=0.674 발산.
  - 엑터·크리틱 동일 옵티마이저·epoch → 크리틱이 비정상 타깃(변화하는 정책 + obs_rms) 추적 실패.
  - **수정**: 크리틱 전용 옵티마이저(lr×3) + n_critic_epochs=10(엑터 4보다 많음).

### 다음 할 일: **Phase 2 재실험** (Fix 1~5 적용 후)

```bash
# seed 0 단독 실행 (약 3분, 결과 먼저 확인)
docker compose run --rm swarm-grpo python src/train_mappo.py --seed 0 --n_episodes 500

# 3 seeds 순차 실행 (약 9분)
docker compose run --rm swarm-grpo bash -c \
  "for seed in 0 1 2; do python src/train_mappo.py --seed \$seed --n_episodes 500; done"

# 주요 옵션
#   --seed             int    random seed (기본 0)
#   --n_episodes       int    학습 에피소드 수 (기본 500)
#   --log_interval     int    로그 출력 간격 (기본 50)
#   --reward_scale     float  보상 스케일링 (기본 0.01)
#   --lambda_forward   float  전진 보상 계수 (기본 0.0, Sanity check용)
#   --n_critic_epochs  int    크리틱 전용 epoch 수 (기본 10)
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

## 9. Phase 2 구현 가이드 (다음 세션 시작점)

`docs/m2grpo-formation-baseline-tasks.md` Phase 2 기준 구현 목표:

```
src/
├── algorithms/
│   ├── __init__.py
│   └── mappo.py          ← 구현 필요
├── utils/
│   ├── __init__.py
│   └── rollout.py        ← 롤아웃 수집 유틸 (구현 필요)
└── train_mappo.py        ← 학습 루프 (구현 필요)
```

**MAPPO 핵심 하이퍼파라미터** (docs 기준):
- Shared policy: MLP hidden=64, 2-layer
- Centralized value: 전체 에이전트 관측 concat → MLP
- GAE λ=0.95, γ=0.99, clip ε=0.2, lr=1e-3, K=10

**통과 기준**: 500 episodes 내 formation error 50% 이상 감소.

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
