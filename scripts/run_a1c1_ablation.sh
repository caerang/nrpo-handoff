#!/usr/bin/env bash
# ─────────────────────────────────────────────────────────────────────────────
# A1+C1 ablation 런처 — `docs/a1c1-cheaptest-plan.md` §C.
#
#   V-formation N=5 (full graph)에서 순수 neighbor를 유지한 채:
#     A1 α-shift  : α ∈ {1.0(현재), 0.75, 0.5} + 끝점 0.0(생보상)
#     C1 Δ-signal : signal ∈ {level(현재), improvement(Δr)}
#   를 (α×signal) 격자로 ablation + M²GRPO(기준) × 3 seed = 8 setting × 3 = 24 run.
#
#   matched footing = final%. NRPO 공통: sigma_mode=global, KL=0.1, lr_decay=1.0, 1000ep, G=10.
#
# 동시성: 8개 setting을 각각 "3 seed 직렬" atomic job으로 묶어(같은 run_dir JSON race 방지)
#         flock 동적 큐로 4 GPU 자동 분산 (resume_trend_phase1.sh 패턴 재사용).
#
# 결과:  results/a1c1/{nrpo,m2grpo}/{run_id}/seed_{0,1,2}/
#          run_id = a{100|75|50|0}_{lv|imp}  (nrpo) | N5 (m2grpo)
# 로그:  logs/a1c1/{method}_{run_id}.log  + (detached 시) driver.log
#
# 사용 (detached, 세션과 무관하게 상주):
#   docker compose run -d --rm --name a1c1 swarm-grpo \
#     bash -c "bash scripts/run_a1c1_ablation.sh > logs/a1c1/driver.log 2>&1"
# dry-run (2ep, 임시경로):
#   NRPO_EP=2 M2_EP=2 SEEDS=0 SAVE_ROOT=/tmp/a1c1dry LOGDIR=/tmp/a1c1drylog \
#     docker compose run --rm swarm-grpo bash scripts/run_a1c1_ablation.sh
# ─────────────────────────────────────────────────────────────────────────────
set -u
cd "$(dirname "$0")/.."

NRPO_EP=${NRPO_EP:-1000}
M2_EP=${M2_EP:-1000}
read -r -a SEEDS <<< "${SEEDS:-0 1 2}"

SAVE_ROOT=${SAVE_ROOT:-results/a1c1}
LOGDIR=${LOGDIR:-logs/a1c1}
N=5
mkdir -p "$LOGDIR"

# ── 잔여 job 목록: "method run_id alpha signal" (m2grpo는 alpha/signal='-') ──
JOBS=$(mktemp /tmp/a1c1_jobs.XXXXXX)
LOCK="${JOBS}.lock"; : > "$LOCK"
cat > "$JOBS" <<'EOF'
nrpo a100_lv 1.0 level
nrpo a075_lv 0.75 level
nrpo a050_lv 0.5 level
nrpo a100_imp 1.0 improvement
nrpo a075_imp 0.75 improvement
nrpo a050_imp 0.5 improvement
nrpo a000_lv 0.0 level
m2grpo N5 - -
EOF
TOTAL=$(wc -l < "$JOBS")

pop() {
  exec 9>"$LOCK"; flock 9
  local line; line=$(head -n1 "$JOBS")
  [ -n "$line" ] && sed -i '1d' "$JOBS"
  flock -u 9
  echo "$line"
}

run_job() {
  local gpu=$1 method=$2 run_id=$3 alpha=$4 signal=$5
  local log="${LOGDIR}/${method}_${run_id}.log"
  echo "[$(date +%H:%M:%S)] GPU${gpu} ▶ ${method} ${run_id} (α=${alpha} sig=${signal})"
  for seed in "${SEEDS[@]}"; do
    case $method in
      nrpo)
        CUDA_VISIBLE_DEVICES=$gpu python src/train_nrpo.py \
          --seed "$seed" --n_agents "$N" --run_id "$run_id" \
          --save_dir "${SAVE_ROOT}/nrpo" --n_episodes "$NRPO_EP" --G 10 \
          --sigma_mode global --kl_coeff 0.1 --lr_decay 1.0 \
          --alpha "$alpha" --signal_mode "$signal" \
          --note "A1C1 alpha=$alpha signal=$signal" ;;
      m2grpo)
        CUDA_VISIBLE_DEVICES=$gpu python src/train_m2grpo.py \
          --seed "$seed" --n_agents "$N" --run_id "$run_id" \
          --save_dir "${SAVE_ROOT}/m2grpo" --n_episodes "$M2_EP" --G 10 \
          --note "A1C1 M2GRPO ref" ;;
    esac
  done >> "$log" 2>&1
  echo "[$(date +%H:%M:%S)] GPU${gpu} ✔ ${method} ${run_id}"
}

worker() {
  local gpu=$1 line
  while :; do
    line=$(pop); [ -z "$line" ] && break
    run_job "$gpu" $line
  done
  echo "[$(date +%H:%M:%S)] GPU${gpu} 큐 소진 — worker 종료"
}

echo "════════ A1C1 ablation: ${TOTAL} job × ${#SEEDS[@]} seed (NRPO_EP=$NRPO_EP M2_EP=$M2_EP) ════════"
START=$(date +%s)
worker 0 & worker 1 & worker 2 & worker 3 &
wait
echo "════════ A1C1 완료. 경과 $(( ($(date +%s)-START)/60 ))분 ════════"
rm -f "$JOBS" "$LOCK"
