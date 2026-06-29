#!/usr/bin/env bash
# ─────────────────────────────────────────────────────────────────────────────
# 외란 cheap-test — common-mode 외란 regime서 이웃-상대가 유리한지 (이중해리).
#
#   λ_disturbance ∈ {0.0(대조), 2.0(강)} × {neighbor(σ=global) | self(step) | M²GRPO} × 3 seed
#   = 6 setting × 3 = 18 run.  V-formation N=5, 1000ep, G=10.
#
# 예측(이중해리): λ=0 → neighbor ≈ self (이웃 무이득, a1c1서 확인). λ=2 → neighbor가
#   공통 외란을 이웃평균으로 상쇄해 robust, self/M²GRPO는 env마다 외란 달라 swamp → neighbor 우위.
#   eval=formation_error(외란 무관)라 누가 *진짜* formation을 배웠나 공정 측정.
#
# 각 setting=3seed 직렬 atomic job → JSON race 없음, flock 동적 큐로 4 GPU 분산. python -u.
# 결과: results/disturbance/{nrpo,m2grpo}/{run_id}/seed_*  (run_id=d{0|2}_{nbr|self|m2})
#
# detached: docker compose run -d --rm --name dist swarm-grpo \
#             bash -c "mkdir -p logs/disturbance; bash scripts/run_disturbance_test.sh > logs/disturbance/driver.log 2>&1"
# dry-run:  NRPO_EP=2 M2_EP=2 SEEDS=0 SAVE_ROOT=/tmp/dd LOGDIR=/tmp/ddl docker compose run --rm swarm-grpo bash scripts/run_disturbance_test.sh
# ─────────────────────────────────────────────────────────────────────────────
set -u
cd "$(dirname "$0")/.."

NRPO_EP=${NRPO_EP:-1000}
M2_EP=${M2_EP:-1000}
read -r -a SEEDS <<< "${SEEDS:-0 1 2}"
SAVE_ROOT=${SAVE_ROOT:-results/disturbance}
LOGDIR=${LOGDIR:-logs/disturbance}
N=5
mkdir -p "$LOGDIR"

# job: "method lambda run_id"
JOBS=$(mktemp /tmp/dist_jobs.XXXXXX); LOCK="${JOBS}.lock"; : > "$LOCK"
cat > "$JOBS" <<'EOF'
nbr 2.0 d2_nbr
self 2.0 d2_self
m2 2.0 d2_m2
nbr 0.0 d0_nbr
self 0.0 d0_self
m2 0.0 d0_m2
EOF
TOTAL=$(wc -l < "$JOBS")

pop() {
  exec 9>"$LOCK"; flock 9
  local line; line=$(head -n1 "$JOBS"); [ -n "$line" ] && sed -i '1d' "$JOBS"
  flock -u 9; echo "$line"
}

run_job() {
  local gpu=$1 method=$2 lam=$3 run_id=$4
  local log="${LOGDIR}/${method}_${run_id}.log"
  echo "[$(date +%H:%M:%S)] GPU${gpu} ▶ ${run_id} (${method}, λ=${lam})"
  for seed in "${SEEDS[@]}"; do
    case $method in
      nbr)
        CUDA_VISIBLE_DEVICES=$gpu python -u src/train_nrpo.py \
          --seed "$seed" --n_agents "$N" --run_id "$run_id" --save_dir "${SAVE_ROOT}/nrpo" \
          --n_episodes "$NRPO_EP" --G 10 --baseline neighbor --sigma_mode global --alpha 1.0 \
          --signal_mode level --kl_coeff 0.1 --lr_decay 1.0 --lambda_disturbance "$lam" \
          --note "dist neighbor λ=$lam" ;;
      self)
        CUDA_VISIBLE_DEVICES=$gpu python -u src/train_nrpo.py \
          --seed "$seed" --n_agents "$N" --run_id "$run_id" --save_dir "${SAVE_ROOT}/nrpo" \
          --n_episodes "$NRPO_EP" --G 10 --baseline self --self_level step \
          --signal_mode level --kl_coeff 0.1 --lr_decay 1.0 --lambda_disturbance "$lam" \
          --note "dist self λ=$lam" ;;
      m2)
        CUDA_VISIBLE_DEVICES=$gpu python -u src/train_m2grpo.py \
          --seed "$seed" --n_agents "$N" --run_id "$run_id" --save_dir "${SAVE_ROOT}/m2grpo" \
          --n_episodes "$M2_EP" --G 10 --lambda_disturbance "$lam" \
          --note "dist M2GRPO λ=$lam" ;;
    esac
  done >> "$log" 2>&1
  echo "[$(date +%H:%M:%S)] GPU${gpu} ✔ ${run_id}"
}

worker() {
  local gpu=$1 line
  while :; do line=$(pop); [ -z "$line" ] && break; run_job "$gpu" $line; done
  echo "[$(date +%H:%M:%S)] GPU${gpu} 큐 소진"
}

echo "════════ 외란 cheap-test: ${TOTAL} setting × ${#SEEDS[@]} seed (NRPO_EP=$NRPO_EP) ════════"
START=$(date +%s)
worker 0 & worker 1 & worker 2 & worker 3 &
wait
echo "════════ 외란 test 완료. 경과 $(( ($(date +%s)-START)/60 ))분 ════════"
rm -f "$JOBS" "$LOCK"
