#!/usr/bin/env bash
# ─────────────────────────────────────────────────────────────────────────────
# Trend-test Phase 1 런처 — large-N sparse-local N-scan.
#
#   4 N × 3 method × 3 seed = 36 run, 4-GPU 병렬.
#   N ∈ {5,10,20,50}, sparse grid 그래프(k=4 국소 관측), formation=grid.
#   method = NRPO(sigma_mode=global, KL=0.1) | M²GRPO | MAPPO(ref).
#
# 동시성 설계:
#   - 12개 (method,N) combo를 4 GPU에 3개씩 round-robin 배치(아래 worker 호출).
#   - 같은 (method,N)의 3 seed는 *같은 GPU에서 순차* → run_dir의 experiment.md
#     JSON 집계 race 방지. 서로 다른 GPU는 서로 다른 run_dir이라 안전.
#   - 가장 무거운 N=50 nrpo/m2grpo combo를 서로 다른 GPU에 배치(부하 균형).
#
# 결과:   results/trend_phase1/{nrpo,m2grpo,mappo}/N{N}/seed_{0,1,2}/
# 로그:   logs/trend_phase1/{method}_N{N}.log
#
# 사용:
#   docker compose run --rm swarm-grpo bash scripts/run_trend_phase1.sh           # 본 실행
#   NRPO_EP=2 M2_EP=2 MAPPO_EP=2 SEEDS="0" \
#     docker compose run --rm swarm-grpo bash scripts/run_trend_phase1.sh         # dry-run
# ─────────────────────────────────────────────────────────────────────────────
set -u

cd "$(dirname "$0")/.."

# ── 설정 (env var로 덮어쓰기 가능: dry-run용) ──
NRPO_EP=${NRPO_EP:-1000}     # NRPO/M²GRPO: G=10 × 1000ep × T=100 = 1M env steps
M2_EP=${M2_EP:-1000}
MAPPO_EP=${MAPPO_EP:-500}    # MAPPO(ref): 단일 env × 500ep = 50k env steps (not budget-matched)
read -r -a SEEDS <<< "${SEEDS:-0 1 2}"

SAVE_ROOT=results/trend_phase1
GRID="--formation grid --graph_type grid --k_obs 4"
mkdir -p logs/trend_phase1

# ── (method,N) combo 실행: 3 seed 순차 (같은 GPU) ──
run_combo() {
  local method=$1 N=$2 gpu=$3
  local run_id="N${N}"
  local log="logs/trend_phase1/${method}_N${N}.log"
  echo "[$(date +%H:%M:%S)] START ${method} N=${N} on GPU${gpu} (seeds: ${SEEDS[*]})" | tee -a "$log"
  for seed in "${SEEDS[@]}"; do
    case $method in
      nrpo)
        CUDA_VISIBLE_DEVICES=$gpu python src/train_nrpo.py \
          --seed "$seed" --n_agents "$N" --run_id "$run_id" \
          --save_dir "${SAVE_ROOT}/nrpo" $GRID \
          --n_episodes "$NRPO_EP" --G 10 \
          --sigma_mode global --kl_coeff 0.1 --lr_decay 1.0 \
          --note "trend P1 NRPO global+KL grid N=$N" ;;
      m2grpo)
        CUDA_VISIBLE_DEVICES=$gpu python src/train_m2grpo.py \
          --seed "$seed" --n_agents "$N" --run_id "$run_id" \
          --save_dir "${SAVE_ROOT}/m2grpo" $GRID \
          --n_episodes "$M2_EP" --G 10 \
          --note "trend P1 M2GRPO grid N=$N" ;;
      mappo)
        CUDA_VISIBLE_DEVICES=$gpu python src/train_mappo.py \
          --seed "$seed" --n_agents "$N" --run_id "$run_id" \
          --save_dir "${SAVE_ROOT}/mappo" $GRID \
          --n_episodes "$MAPPO_EP" --n_critic_epochs 30 \
          --note "trend P1 MAPPO ref grid N=$N" ;;
    esac
  done >> "$log" 2>&1
  echo "[$(date +%H:%M:%S)] DONE  ${method} N=${N} on GPU${gpu}" | tee -a "$log"
}

# ── GPU worker: 배정된 combo들을 순차 실행 ──
worker() {
  local gpu=$1; shift
  for combo in "$@"; do
    run_combo "${combo%:*}" "${combo#*:}" "$gpu"
  done
}

echo "════════ Trend Phase 1 시작: NRPO_EP=$NRPO_EP M2_EP=$M2_EP MAPPO_EP=$MAPPO_EP seeds=[${SEEDS[*]}] ════════"
START=$(date +%s)

# combo→GPU 배치 (각 GPU가 N=50 무거운 것 분산, 3 combo씩)
worker 0 nrpo:50   m2grpo:20 mappo:10 &
worker 1 m2grpo:50 mappo:20 nrpo:5   &
worker 2 mappo:50  nrpo:10   m2grpo:5 &
worker 3 nrpo:20   m2grpo:10 mappo:5  &
wait

echo "════════ 전체 완료. 경과: $(( ($(date +%s) - START) / 60 )) 분 ════════"
echo "결과: ${SAVE_ROOT}/{nrpo,m2grpo,mappo}/N*/  | 로그: logs/trend_phase1/"
