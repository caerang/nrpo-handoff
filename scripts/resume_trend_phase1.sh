#!/usr/bin/env bash
# ─────────────────────────────────────────────────────────────────────────────
# Trend-test Phase 1 RESUME 런처 — 남은 24 seed를 4 GPU에 동적 부하분산.
#
# 1차 run(scripts/run_trend_phase1.sh)에서 N=50 비용(seed당 ~4h)이 커서 GPU0/1에
# 묶이고 GPU2가 유휴가 되는 불균형 발생 → 완료된 12 seed는 보존하고 남은 24 seed만
# 재스케줄. 핵심:
#   - 다중-seed combo(예: m2grpo N20 0,1,2)는 *1개 atomic job*으로 한 GPU에서 직렬
#     → 같은 run_dir의 experiment.md JSON race 없음.
#   - 무거운 N=50 잔여 seed(nrpo/m2grpo 각 2개)만 *per-seed run_id*(N50_s1/_s2)로 분리
#     → 서로 다른 GPU에서 병렬 가능, dir 분리라 race 없음.
#   - flock 동적 큐: 4 worker가 무거운 것부터 pull → 공유 박스 경합에도 자동 균형.
#
# 완료(skip) seed: nrpo N10{0,1,2} N20{0,1} N50{0} | m2grpo N5{0,1} N50{0} | mappo N50{0,1,2}
#
# 결과:  results/trend_phase1/{method}/{run_id}/seed_{seed}/   (run_id=N{N} 또는 N50_s{seed})
# 로그:  logs/trend_phase1/{method}_{run_id}.log
#
# 사용:  docker compose run --rm swarm-grpo bash scripts/resume_trend_phase1.sh
#        NRPO_EP=2 M2_EP=2 MAPPO_EP=2 docker compose run ... (dry-run)
# ─────────────────────────────────────────────────────────────────────────────
set -u
cd "$(dirname "$0")/.."

NRPO_EP=${NRPO_EP:-1000}
M2_EP=${M2_EP:-1000}
MAPPO_EP=${MAPPO_EP:-500}

SAVE_ROOT=${SAVE_ROOT:-results/trend_phase1}   # dry-run: 임시 경로로 덮어쓰기
LOGDIR=${LOGDIR:-logs/trend_phase1}
GRID="--formation grid --graph_type grid --k_obs 4"
mkdir -p "$LOGDIR"

# ── 잔여 job 목록 (heaviest first): "method N seeds run_id" ──
JOBS=$(mktemp /tmp/trend_jobs.XXXXXX)
LOCK="${JOBS}.lock"; : > "$LOCK"
cat > "$JOBS" <<'EOF'
m2grpo 20 0,1,2 N20
nrpo 50 1 N50_s1
nrpo 50 2 N50_s2
m2grpo 50 1 N50_s1
m2grpo 50 2 N50_s2
m2grpo 10 0,1,2 N10
nrpo 20 2 N20
nrpo 5 0,1,2 N5
mappo 20 0,1,2 N20
m2grpo 5 2 N5
mappo 10 0,1,2 N10
mappo 5 0,1,2 N5
EOF
TOTAL=$(wc -l < "$JOBS")

# ── 큐에서 한 줄 atomic pop ──
pop() {
  exec 9>"$LOCK"; flock 9
  local line; line=$(head -n1 "$JOBS")
  [ -n "$line" ] && sed -i '1d' "$JOBS"
  flock -u 9
  echo "$line"
}

# ── 한 job 실행: seeds(콤마)를 순차로 ──
run_job() {
  local gpu=$1 method=$2 N=$3 seeds=$4 run_id=$5
  local log="${LOGDIR}/${method}_${run_id}.log"
  echo "[$(date +%H:%M:%S)] GPU${gpu} ▶ ${method} N=${N} seeds=${seeds} run_id=${run_id}"
  for seed in ${seeds//,/ }; do
    case $method in
      nrpo)
        CUDA_VISIBLE_DEVICES=$gpu python src/train_nrpo.py \
          --seed "$seed" --n_agents "$N" --run_id "$run_id" \
          --save_dir "${SAVE_ROOT}/nrpo" $GRID --n_episodes "$NRPO_EP" --G 10 \
          --sigma_mode global --kl_coeff 0.1 --lr_decay 1.0 \
          --note "trend P1 NRPO global+KL grid N=$N" ;;
      m2grpo)
        CUDA_VISIBLE_DEVICES=$gpu python src/train_m2grpo.py \
          --seed "$seed" --n_agents "$N" --run_id "$run_id" \
          --save_dir "${SAVE_ROOT}/m2grpo" $GRID --n_episodes "$M2_EP" --G 10 \
          --note "trend P1 M2GRPO grid N=$N" ;;
      mappo)
        CUDA_VISIBLE_DEVICES=$gpu python src/train_mappo.py \
          --seed "$seed" --n_agents "$N" --run_id "$run_id" \
          --save_dir "${SAVE_ROOT}/mappo" $GRID --n_episodes "$MAPPO_EP" --n_critic_epochs 30 \
          --note "trend P1 MAPPO ref grid N=$N" ;;
    esac
  done >> "$log" 2>&1
  echo "[$(date +%H:%M:%S)] GPU${gpu} ✔ ${method} ${run_id}"
}

# ── GPU worker: 큐가 빌 때까지 pull ──
worker() {
  local gpu=$1 line
  while :; do
    line=$(pop); [ -z "$line" ] && break
    run_job "$gpu" $line
  done
  echo "[$(date +%H:%M:%S)] GPU${gpu} 큐 소진 — worker 종료"
}

echo "════════ RESUME: 남은 ${TOTAL} job (NRPO_EP=$NRPO_EP M2_EP=$M2_EP MAPPO_EP=$MAPPO_EP) ════════"
START=$(date +%s)
worker 0 & worker 1 & worker 2 & worker 3 &
wait
echo "════════ RESUME 완료. 경과 $(( ($(date +%s)-START)/60 ))분 ════════"
rm -f "$JOBS" "$LOCK"
