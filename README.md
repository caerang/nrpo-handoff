# swarm-grpo

**NRPO: Neighbor-Relative Policy Optimization for Swarm Formation Control**

GRPO/M²GRPO(arXiv:2604.19404)의 "그룹"을 *공간 이웃 에이전트*로 재정의한 **NRPO** 알고리즘을,
V-formation 편대 제어에서 M²GRPO baseline과 공정하게 비교·분석한 연구 프로젝트.

> **주요 결과 (2026-07, 정직한 음성/진단 결과):** NRPO는 에이전트 수 N을 키워도 M²GRPO를
> **성능에서 넘지 못한다.** 원인은 advantage 분자가 그래프 라플라시안으로 협력 목적(common mode)을
> *N과 무관하게* 제거하는 구조적 한계이며, 겉보기 이득은 이웃/step-level/KL이 아니라 학습 설정 튜닝에서
> 온다. 논문/전달 패키지는 [`docs/paper-en/main_v3.pdf`](docs/paper-en/), [`docs/handoff/`](docs/handoff/) 참조.

---

## 핵심 결과 요약

| # | 실험 | 결과 |
|---|------|------|
| E1 | 소규모 V(N=5) 공정 재집계(matched footing) | H1(NRPO 우위) **기각** — best 동률, final 열세, drift 더 큼 |
| E2 | 분모 σ 교체(neighbor→global) | drift 제거되나 성능 우위 없음 → "분모는 원인 아님" |
| **E3** | **N-scan (N∈{5,10,20,50}, 희소 국소 그래프)** | **대규모 가설 KILL** — Δ(NRPO−M²GRPO) = {−17.8,−22.6,−1.9,−16.0}, 추세 없음 |
| E4 | 근본 원인(이론) | 분자 = $(L_{rw}r)_i$, $L_{rw}\mathbf{1}{=}0$ → common mode(협력 목적) 제거, **N-무관 구조적 한계** |
| E5 | 통제 귀인(V N=5) | 이웃·step·α·KL 전부 레버 아님; M²GRPO 대비 차이는 학습설정(lr/clip) |
| E6 | 외란 regime | 이중해리 양성처럼 보이나 contrived → 우월성 근거 불채택 |
| E7 | 선행조사·포지셔닝 | factoredness/difference-reward(Wolpert&Tumer, Agogino&Tumer) 원리의 사례 — novelty 정직 축소 |

> 종합 보고: [`docs/internal-report-nrpo-largeN.md`](docs/internal-report-nrpo-largeN.md) ·
> 지도교수 전달 요약: [`docs/handoff/01_handoff-summary-for-advisor.md`](docs/handoff/)

---

## 빠른 시작 (Docker)

### 사전 요구사항

| 항목 | 버전 |
|------|------|
| NVIDIA Driver | ≥ 550.x (CUDA 12.4) |
| Docker / Compose | ≥ 24.0 / ≥ 2.20 |
| NVIDIA Container Toolkit | 필요 |

> `docker-compose.yml`은 `network_mode: host` 사용(bridge 서브넷 고갈 환경 대응).

### 서비스 두 개

| 서비스 | 용도 | 이미지 |
|--------|------|--------|
| `swarm-grpo` | 학습·실험 (GPU) | `swarm-grpo:latest` (Dockerfile) |
| `latex` | 논문/포스터 PDF 컴파일 (한글 지원 포함) | `swarm-grpo-latex:latest` (Dockerfile.latex) |

```bash
# 이미지 빌드 (최초 1회)
docker compose build            # 학습 이미지
docker compose build latex      # LaTeX 이미지

# 대화형 세션
docker compose run --rm swarm-grpo bash

# 단일 스크립트
docker compose run --rm swarm-grpo python src/train_mappo.py --seed 0
```

### 환경 검증

```bash
docker compose run --rm swarm-grpo python -c \
  "import torch; print('CUDA:', torch.cuda.is_available(), torch.cuda.get_device_name(0))"
docker compose run --rm swarm-grpo python -c \
  "from src.envs import VFormationEnv; e=VFormationEnv(n_agents=5); print('obs_dim', e.obs_dim)"
```

---

## 프로젝트 구조

```
swarm-grpo/
├── Dockerfile                  # 학습 이미지 (pytorch 2.4.0-cuda12.4)
├── Dockerfile.latex            # LaTeX 이미지 (kaia.cls + 한글 kotex)
├── docker-compose.yml
├── src/
│   ├── envs/v_formation_env.py     # VFormationEnv (V/grid 편대, 국소관측, 외란)
│   ├── algorithms/                 # mappo.py, m2grpo.py, nrpo.py
│   ├── train_{mappo,m2grpo,nrpo}.py
│   └── utils/                      # rollout, parallel_envs, running_stats, experiment_log
├── tests/                      # 단위테스트 (TDD)
├── scripts/                    # 실험 런처·집계 (run_trend_phase1.sh, aggregate_*.py 등)
├── results/                    # 실험 결과 (experiment_results.json, 곡선, 체크포인트)
└── docs/
    ├── handoff/                # 지도교수 전달 패키지 (읽는 순서 번호)
    ├── paper-en/  poster-en/   # 논문(main_v3)·포스터(EN/KO)
    └── *.md                    # 결과·분석·설계 노트
```

---

## 실험 실행

### 개별 알고리즘 학습 (V-formation)

```bash
# MAPPO (참고 baseline, 중앙 critic)
docker compose run --rm swarm-grpo python src/train_mappo.py --seed 0 --n_agents 5

# M²GRPO (1순위 critic-free baseline)
docker compose run --rm swarm-grpo python src/train_m2grpo.py --seed 0 --n_agents 5

# NRPO (이웃-상대, +KL)
docker compose run --rm swarm-grpo python src/train_nrpo.py \
  --seed 0 --n_agents 5 --sigma_mode global --kl_coeff 0.1 --lr_decay 1.0
```

주요 NRPO 플래그: `--formation {v,grid}`, `--graph_type {full,ring,grid}`, `--k_obs K`(국소관측),
`--sigma_mode {neighbor,global,running}`, `--alpha`(부분 common 복원), `--signal_mode {level,improvement}`,
`--baseline {neighbor,self}`, `--lambda_disturbance`(공통 외란).

### N-scan 추세 실험 (E3, 핵심) 및 집계

```bash
# 4-GPU 병렬, detached 권장 (N∈{5,10,20,50} × 3 method × 3 seed)
docker compose run -d --rm swarm-grpo bash scripts/run_trend_phase1.sh
# 집계
python3 scripts/aggregate_trend_phase1.py     # → docs/trend-phase1-results.md
```

### 테스트

```bash
docker compose run --rm swarm-grpo bash -c "pip install pytest -q; python -m pytest tests/ -q"
```

### 논문/포스터 컴파일

```bash
docker compose run --rm latex bash scripts/compile_latex.sh docs/paper-en main_v3
docker compose run --rm latex bash scripts/compile_latex.sh docs/poster-en poster.main_v1
docker compose run --rm latex bash scripts/compile_latex.sh docs/poster-en poster.main_v1.ko  # 한글
```

---

## 진행 상태

| Phase / 실험 | 내용 | 상태 |
|---|---|---|
| Phase 0–1 | Docker 환경 · VFormationEnv | ✅ |
| Phase 2–3 | MAPPO · M²GRPO 재현(3 seeds PASS) | ✅ |
| Phase 4 | NRPO + KL (N=3/5/7) | ✅ |
| E1–E2 | 공정 재집계 · 분모 교체 | ✅ (H1 기각) |
| **E3** | **N-scan 대규모 가설 검증** | ✅ **(KILL)** |
| E4–E5 | 근본 원인(이론) · 통제 귀인 | ✅ |
| E6–E7 | 외란 regime · 선행조사 | ✅ |
| 집필 | 정직한 음성/진단 논문(main_v3)·포스터(EN/KO)·전달 패키지 | ✅ |

> 결론: NRPO의 이웃-상대 credit은 스케일로도 M²GRPO를 넘지 못함(구조적 한계). 정직한 산출 =
> 음성/진단 결과 + 메커니즘 규명. 상세·다음 수는 `docs/handoff/` 및 `docs/internal-report-nrpo-largeN.md`.

---

## 참고 논문

- **M²GRPO**: Feng et al., arXiv:2604.19404 (2026) — 1순위 baseline
- **GRPO (DeepSeekMath)**: Shao et al., arXiv:2402.03300 (2024)
- **MAPPO**: Yu et al., NeurIPS 2021 — 참고 baseline
- **Difference reward / factoredness**: Wolpert & Tumer, *Adv. Complex Systems* (2001); Agogino & Tumer, AAMAS (2004) — 진단의 상위 원리
- **Consensus / Graph Laplacian**: Olfati-Saber & Murray, *IEEE TAC* (2004)
