# 실험 실행 가이드

> **마지막 업데이트**: 2026-05-22  
> **환경**: Docker (`pytorch/pytorch:2.4.0-cuda12.4-cudnn9-devel`)  
> **지원 알고리즘**: MAPPO · M²GRPO · NRPO

---

## 1. 결과 저장 구조

모든 실험은 **타임스탬프 기반 Run ID** 아래에 저장된다.

```
results/
├── mappo/
│   └── 2026-05-22_14-30-00/          ← Run ID (타임스탬프 또는 지정값)
│       ├── seed_0/
│       │   ├── checkpoints/
│       │   │   ├── final.pt          ← 최종 체크포인트
│       │   │   └── best.pt           ← 최고 eval 시점 (NRPO만)
│       │   ├── learning_curve.png
│       │   ├── trajectory.png
│       │   └── logs/                 ← TensorBoard 로그
│       ├── seed_1/
│       ├── seed_2/
│       ├── experiment.md             ← 실험 로그 (seed 완료마다 자동 업데이트)
│       └── experiment_results.json   ← 원시 결과 (마크다운 소스)
├── m2grpo/
│   └── ...
└── nrpo/
    └── ...
```

### Run ID 지정 방법

```bash
# ① 자동 (seed마다 별도 폴더 — 단독 실험용)
python src/train_nrpo.py --seed 0

# ② 공유 Run ID (여러 seed를 한 폴더로 묶기 — 표준 방식)
RUN_ID=$(date +%Y-%m-%d_%H-%M-%S)
for seed in 0 1 2; do
  python src/train_nrpo.py --seed $seed --run_id $RUN_ID
done

# ③ 의미 있는 이름 직접 지정
RUN_ID="n5-full-graph-v1"
for seed in 0 1 2; do
  python src/train_nrpo.py --seed $seed --run_id $RUN_ID
done
```

### 실험 목적 기록 (`--note`)

```bash
python src/train_nrpo.py --seed 0 --run_id $RUN_ID \
  --note "N=5 full graph, lr_decay=0.1, M²GRPO 비교 준비"
```

`--note` 내용은 `experiment.md`의 **실험 목적** 섹션에 기록된다.

---

## 2. MAPPO 실험

### 기본 실행

```bash
# 단일 seed (약 8분)
docker compose run --rm swarm-grpo \
  python src/train_mappo.py --seed 0

# 3 seeds 표준 실행 (약 25분)
docker compose run --rm swarm-grpo bash -c "
  RUN_ID=\$(date +%Y-%m-%d_%H-%M-%S)
  for seed in 0 1 2; do
    python src/train_mappo.py --seed \$seed \
      --run_id \$RUN_ID \
      --note 'MAPPO N=3 baseline'
  done"
```

### 전체 인수 목록

| 인수 | 기본값 | 설명 |
|------|--------|------|
| `--seed` | `0` | 랜덤 시드 |
| `--n_agents` | `3` | 에이전트 수 (3, 5, 7) |
| `--n_episodes` | `500` | 학습 에피소드 수 |
| `--reward_scale` | `0.1` | 보상 스케일링 |
| `--lambda_forward` | `0.0` | 전진 보상 계수 (0.0=비활성) |
| `--entropy_coeff` | `0.0` | 엔트로피 정규화 계수 |
| `--n_critic_epochs` | `30` | Critic 전용 업데이트 epoch 수 |
| `--save_dir` | `results/mappo` | 결과 저장 기본 경로 |
| `--run_id` | *(자동)* | 실험 Run ID |
| `--note` | `""` | 실험 목적 메모 |

### N=5 MAPPO 실행

```bash
docker compose run --rm swarm-grpo bash -c "
  RUN_ID=\$(date +%Y-%m-%d_%H-%M-%S)
  for seed in 0 1 2; do
    python src/train_mappo.py --seed \$seed --n_agents 5 \
      --run_id \$RUN_ID --note 'MAPPO N=5 baseline'
  done"
```

---

## 3. M²GRPO 실험

### 기본 실행

```bash
# 단일 seed (약 17분)
docker compose run --rm swarm-grpo \
  python src/train_m2grpo.py --seed 0

# 3 seeds 표준 실행 (약 55분)
docker compose run --rm swarm-grpo bash -c "
  RUN_ID=\$(date +%Y-%m-%d_%H-%M-%S)
  for seed in 0 1 2; do
    python src/train_m2grpo.py --seed \$seed \
      --run_id \$RUN_ID \
      --note 'M2GRPO N=3 baseline'
  done"
```

### 전체 인수 목록

| 인수 | 기본값 | 설명 |
|------|--------|------|
| `--seed` | `0` | 랜덤 시드 |
| `--n_agents` | `3` | 에이전트 수 |
| `--n_episodes` | `1000` | 학습 에피소드 수 |
| `--G` | `10` | 병렬 환경 수 |
| `--n_epochs` | `4` | PPO inner epoch 수 |
| `--reward_scale` | `0.1` | 보상 스케일링 |
| `--lambda_forward` | `0.0` | 전진 보상 계수 |
| `--entropy_coeff` | `0.0` | 엔트로피 정규화 계수 |
| `--save_dir` | `results/m2grpo` | 결과 저장 기본 경로 |
| `--run_id` | *(자동)* | 실험 Run ID |
| `--note` | `""` | 실험 목적 메모 |

### N=5 M²GRPO 실행 (H1 가설 검증)

```bash
docker compose run --rm swarm-grpo bash -c "
  RUN_ID=\$(date +%Y-%m-%d_%H-%M-%S)
  for seed in 0 1 2; do
    python src/train_m2grpo.py --seed \$seed --n_agents 5 \
      --run_id \$RUN_ID --note 'M2GRPO N=5, NRPO N=5 비교용'
  done"
```

---

## 4. NRPO 실험

### 기본 실행

```bash
# 단일 seed (약 25분)
docker compose run --rm swarm-grpo \
  python src/train_nrpo.py --seed 0

# 3 seeds 표준 실행 (약 80분)
docker compose run --rm swarm-grpo bash -c "
  RUN_ID=\$(date +%Y-%m-%d_%H-%M-%S)
  for seed in 0 1 2; do
    python src/train_nrpo.py --seed \$seed \
      --run_id \$RUN_ID \
      --note 'NRPO N=3 full graph'
  done"
```

### 전체 인수 목록

| 인수 | 기본값 | 설명 |
|------|--------|------|
| `--seed` | `0` | 랜덤 시드 |
| `--n_agents` | `3` | 에이전트 수 |
| `--n_episodes` | `1000` | 학습 에피소드 수 |
| `--G` | `10` | 병렬 환경 수 |
| `--n_epochs` | `4` | PPO inner epoch 수 |
| `--graph_type` | `full` | 이웃 그래프 유형 (`full`) |
| `--lr` | `3e-4` | Actor learning rate |
| `--adv_clip` | `5.0` | Advantage 클리핑 범위 (0=비활성) |
| `--lr_decay` | `0.1` | n_episodes//2 시점 lr 감소 비율 (1.0=비활성) |
| `--reward_scale` | `0.1` | 보상 스케일링 |
| `--lambda_forward` | `0.0` | 전진 보상 계수 |
| `--entropy_coeff` | `0.0` | 엔트로피 정규화 계수 |
| `--save_dir` | `results/nrpo` | 결과 저장 기본 경로 |
| `--run_id` | *(자동)* | 실험 Run ID |
| `--note` | `""` | 실험 목적 메모 |

### N=5 NRPO 실행

```bash
docker compose run --rm swarm-grpo bash -c "
  RUN_ID=\$(date +%Y-%m-%d_%H-%M-%S)
  for seed in 0 1 2; do
    python src/train_nrpo.py --seed \$seed --n_agents 5 \
      --run_id \$RUN_ID \
      --note 'NRPO N=5 full graph, Signal Degradation 완화 검증'
  done"
```

### lr_decay 비활성화 (N=5 권장 대안)

```bash
# N=5는 수렴이 느려서 lr_decay 없이 전 구간 lr=3e-4로 실험할 때
python src/train_nrpo.py --seed 0 --n_agents 5 \
  --lr_decay 1.0 --n_episodes 1500 \
  --note 'N=5 lr_decay 없음, 1500ep'
```

---

## 5. 결과 확인

### experiment.md 확인

```bash
# 최신 run의 실험 로그 확인
cat results/nrpo/$(ls -t results/nrpo/ | head -1)/experiment.md

# 특정 run_id 확인
cat results/nrpo/2026-05-22_14-30-00/experiment.md
```

### TensorBoard

```bash
docker compose run --rm --service-ports swarm-grpo \
  tensorboard --logdir results/ --host 0.0.0.0 --port 6006
# 브라우저: http://localhost:6006
```

### 체크포인트 로드

```python
from src.algorithms.nrpo import NRPO
from src.algorithms.nrpo import make_neighbor_graph
import numpy as np

graph = make_neighbor_graph(5, "full")
agent = NRPO(obs_dim=22, act_dim=2, n_agents=5, neighbor_graph=graph)

# 최고 eval 시점 모델 로드
agent.load("results/nrpo/2026-05-22_14-30-00/seed_0/checkpoints/best.pt")
```

---

## 6. 공통 패턴: 3 알고리즘 동시 비교 실험

```bash
# N=5 3-way 비교 실험 (H1 가설 검증)
docker compose run --rm swarm-grpo bash -c "
  RUN_NRPO=nrpo-n5-\$(date +%H%M%S)
  RUN_M2=m2grpo-n5-\$(date +%H%M%S)
  RUN_MAPPO=mappo-n5-\$(date +%H%M%S)

  echo '=== NRPO N=5 ==='
  for seed in 0 1 2; do
    python src/train_nrpo.py --seed \$seed --n_agents 5 \
      --run_id \$RUN_NRPO --note 'N=5 3way 비교'
  done

  echo '=== M2GRPO N=5 ==='
  for seed in 0 1 2; do
    python src/train_m2grpo.py --seed \$seed --n_agents 5 \
      --run_id \$RUN_M2 --note 'N=5 3way 비교'
  done

  echo '=== MAPPO N=5 ==='
  for seed in 0 1 2; do
    python src/train_mappo.py --seed \$seed --n_agents 5 \
      --run_id \$RUN_MAPPO --note 'N=5 3way 비교'
  done"
```

---

## 7. 자주 하는 실수

| 실수 | 증상 | 해결 |
|------|------|------|
| `--run_id` 미지정 시 seed 수만큼 폴더 생성 | `results/nrpo/` 아래 3개 별도 폴더 | `RUN_ID` 변수로 묶기 |
| N=5 실험에서 `--n_agents` 누락 | N=3 결과가 저장됨 | `--n_agents 5` 명시 |
| 기존 실험 덮어쓰기 걱정 | — | Run ID가 다르면 별도 폴더 → 덮어쓰기 없음 |
| `--lr_decay 0.1`이 N=5에서 너무 이른 decay | Seed 2 정체 | `--lr_decay 1.0` 또는 `--n_episodes 1500` 시도 |
