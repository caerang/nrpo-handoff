# swarm-grpo

**NRPO: Neighbor-Relative Policy Optimization for Swarm Formation Control**

M²GRPO (arXiv:2604.19404)를 formation control task에서 baseline으로 재현하고,  
이웃 기반 그룹 어드밴티지를 핵심으로 하는 **NRPO** 알고리즘을 개발하는 연구 프로젝트.

---

## 빠른 시작

### 1. 사전 요구사항

| 항목 | 버전 |
|------|------|
| NVIDIA Driver | ≥ 550.x (CUDA 12.4 지원) |
| Docker | ≥ 24.0 |
| Docker Compose | ≥ 2.20 |
| NVIDIA Container Toolkit | 설치 필요 (아래 참조) |

> **네트워크 설정**: `docker-compose.yml`은 `network_mode: host`를 사용합니다.
> Docker bridge 서브넷이 고갈된 환경에서도 정상 동작하며, 별도 포트 매핑 없이 호스트 포트를 그대로 사용합니다.

**NVIDIA Container Toolkit 설치** (미설치 시):

```bash
# Ubuntu 22.04 기준
curl -fsSL https://nvidia.github.io/libnvidia-container/gpgkey | \
    sudo gpg --dearmor -o /usr/share/keyrings/nvidia-container-toolkit-keyring.gpg

curl -s -L https://nvidia.github.io/libnvidia-container/stable/deb/nvidia-container-toolkit.list | \
    sed 's#deb https://#deb [signed-by=/usr/share/keyrings/nvidia-container-toolkit-keyring.gpg] https://#g' | \
    sudo tee /etc/apt/sources.list.d/nvidia-container-toolkit.list

sudo apt-get update && sudo apt-get install -y nvidia-container-toolkit
sudo systemctl restart docker
```

---

### 2. Docker 이미지 빌드

```bash
# 프로젝트 루트에서 실행
cd /path/to/swarm-grpo

# 이미지 빌드 (최초 1회, 약 10–15분 소요)
docker compose build

# 또는 직접 빌드
docker build -t swarm-grpo:latest .
```

빌드 완료 후 확인:

```bash
docker images | grep swarm-grpo
```

---

### 3. 컨테이너 실행

#### 대화형 세션 (개발 / 실험)

```bash
# docker-compose로 실행 (권장)
docker compose run --rm swarm-grpo bash

# 또는 직접 실행
docker run --rm -it \
    --gpus all \
    --network host \
    --ipc host \
    --shm-size 8g \
    -v $(pwd):/workspace \
    -w /workspace \
    swarm-grpo:latest bash
```

#### 백그라운드 데몬으로 실행

```bash
docker compose up -d
docker compose exec swarm-grpo bash
```

#### 단일 스크립트 실행

```bash
docker compose run --rm swarm-grpo python src/train_mappo.py --seed 0
# 컨테이너 내부에서 /workspace가 호스트 프로젝트 루트에 해당
```

---

### 4. 환경 검증

컨테이너 내부에서 실행:

```bash
# GPU 인식 확인
python -c "import torch; print('CUDA:', torch.cuda.is_available()); print('Device:', torch.cuda.get_device_name(0))"

# PettingZoo 확인
python -c "import pettingzoo; print('PettingZoo:', pettingzoo.__version__)"

# Gymnasium 확인
python -c "import gymnasium; print('Gymnasium:', gymnasium.__version__)"
```

예상 출력:
```
CUDA: True
Device: NVIDIA RTX 6000 Ada Generation
PettingZoo: 1.24.x
Gymnasium: 0.29.x
```

---

## 설치된 주요 라이브러리

| 라이브러리 | 버전 | 용도 |
|-----------|------|------|
| `torch` | 2.4.0 (CUDA 12.4) | 딥러닝 프레임워크 |
| `pettingzoo[mpe]` | 1.26.1 | Multi-agent 환경 (MPE `simple_spread` 등) |
| `gymnasium` | 1.3.0 | RL 환경 표준 인터페이스 |
| `numpy` | 1.26.4 | 수치 연산 |
| `matplotlib` | 3.10.9 | 실험 결과 시각화 |
| `tensorboard` | 2.20.0 | 학습 곡선 로깅 |
| `seaborn` | 0.13.2 | 통계 시각화 |
| `tqdm` | ≥ 4.66 | 진행률 표시 |
| `scipy` | 1.17.1 | 과학 계산 |

---

## 프로젝트 구조

```
swarm-grpo/
├── Dockerfile
├── docker-compose.yml
├── requirements.txt
├── README.md
├── docs/                        # 연구 노트 (논문 분석, 알고리즘 설계)
│   ├── CLAUDE.md
│   ├── nrpo-research-proposal.md
│   ├── m2grpo-formation-baseline-tasks.md
│   └── quick_review/
├── src/                         # 소스 코드 (구현 예정)
│   ├── envs/                    # Formation 환경
│   ├── algorithms/              # MAPPO, M²GRPO, NRPO
│   └── utils/                   # 공통 유틸리티
└── results/                     # 실험 결과 (자동 생성)
    └── m2grpo_baseline/
```

---

## 실험 실행

### Phase 1 — 환경 검증

```bash
docker compose run --rm swarm-grpo python scripts/verify_env.py
```

### Phase 2 — MAPPO sanity check

```bash
# seed 0 단독 (약 3분)
docker compose run --rm swarm-grpo python src/train_mappo.py --seed 0 --n_episodes 500

# 3 seeds 순차 실행 (약 9분)
docker compose run --rm swarm-grpo bash -c \
  "for seed in 0 1 2; do python src/train_mappo.py --seed \$seed --n_episodes 500; done"
```

주요 옵션:

| 옵션 | 기본값 | 설명 |
|------|--------|------|
| `--seed` | 0 | random seed |
| `--n_episodes` | 500 | 학습 에피소드 수 |
| `--reward_scale` | 0.01 | 보상 스케일링 (critic 안정화) |
| `--save_dir` | `results/m2grpo_baseline/mappo` | 결과 저장 경로 |

결과: `results/m2grpo_baseline/mappo/seed_{N}/learning_curve.png`, `trajectory.png`

---

## 실험 계획 (m2grpo-formation-baseline-tasks.md 기준)

| Phase | 내용 | 상태 |
|-------|------|------|
| **Phase 0** | 환경·의존성 설치 | ✅ 완료 |
| **Phase 1** | V-formation 환경 구현 | ✅ 완료 |
| **Phase 2** | MAPPO sanity check | 🔲 실험 실행 필요 |
| **Phase 3** | MAGRPO 어드밴티지 구현 | 🔲 예정 |
| **Phase 4** | 실험 실행 + 비교 | 🔲 예정 |
| **Phase 5** | 디버깅 | 🔲 필요 시 |
| **Phase 6** | 결과 정리 + NRPO 준비 | 🔲 예정 |

자세한 내용은 `docs/m2grpo-formation-baseline-tasks.md` 참조.

---

## 참고 논문

- **M²GRPO**: Feng et al., arXiv:2604.19404 (2026)
- **GRPO 원조 (DeepSeekMath)**: Shao et al., arXiv:2402.03300 (2024)
- **MAPPO**: Yu et al., NeurIPS 2021
