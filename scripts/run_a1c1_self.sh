#!/usr/bin/env bash
# ─────────────────────────────────────────────────────────────────────────────
# A1C1 귀인 실험 2 — self-baseline 셀 (M²GRPO식 G축 self-baseline, 이웃 없음).
#   self_imp = baseline=self, signal=improvement   ← 핵심: "Δ가 이웃 아닌 baseline으로도 통하나"
#   self_lv  = baseline=self, signal=level         ← 2×2 완성용
# neighbor+Δ(a*_imp) vs self+Δ(self_imp) 비교 → 이웃의 순수 기여 분리.
#
# per-seed run_id(self_imp_s0..)로 JSON race 회피, flock 동적 큐로 4 GPU 분산.
# python -u 로 로그 실시간(버퍼링 방지).
#
# 결과: results/a1c1/nrpo/{cell}_s{seed}/seed_{seed}/  (aggregate_a1c1.py가 병합)
# 사용(detached): docker compose run -d --rm --name a1c1self swarm-grpo \
#                   bash -c "mkdir -p logs/a1c1; bash scripts/run_a1c1_self.sh > logs/a1c1/self_driver.log 2>&1"
# dry-run: NRPO_EP=2 SAVE_ROOT=/tmp/s LOGDIR=/tmp/sl docker compose run --rm swarm-grpo bash scripts/run_a1c1_self.sh
# ─────────────────────────────────────────────────────────────────────────────
set -u
cd "$(dirname "$0")/.."

NRPO_EP=${NRPO_EP:-1000}
SAVE_ROOT=${SAVE_ROOT:-results/a1c1}
LOGDIR=${LOGDIR:-logs/a1c1}
N=5
mkdir -p "$LOGDIR"

# job: "cell signal seed"  (per-seed)
JOBS=$(mktemp /tmp/a1c1self_jobs.XXXXXX); LOCK="${JOBS}.lock"; : > "$LOCK"
cat > "$JOBS" <<'EOF'
self_imp improvement 0
self_imp improvement 1
self_imp improvement 2
self_lv level 0
self_lv level 1
self_lv level 2
EOF
TOTAL=$(wc -l < "$JOBS")

pop() {
  exec 9>"$LOCK"; flock 9
  local line; line=$(head -n1 "$JOBS"); [ -n "$line" ] && sed -i '1d' "$JOBS"
  flock -u 9; echo "$line"
}

run_job() {
  local gpu=$1 cell=$2 signal=$3 seed=$4
  local run_id="${cell}_s${seed}"
  echo "[$(date +%H:%M:%S)] GPU${gpu} ▶ ${run_id} (self+${signal})"
  CUDA_VISIBLE_DEVICES=$gpu python -u src/train_nrpo.py \
    --seed "$seed" --n_agents "$N" --run_id "$run_id" \
    --save_dir "${SAVE_ROOT}/nrpo" --n_episodes "$NRPO_EP" --G 10 \
    --baseline self --signal_mode "$signal" --kl_coeff 0.1 --lr_decay 1.0 \
    --note "attrib self+${signal}" > "${LOGDIR}/nrpo_${run_id}.log" 2>&1
  echo "[$(date +%H:%M:%S)] GPU${gpu} ✔ ${run_id}"
}

worker() {
  local gpu=$1 line
  while :; do line=$(pop); [ -z "$line" ] && break; run_job "$gpu" $line; done
  echo "[$(date +%H:%M:%S)] GPU${gpu} 큐 소진"
}

echo "════════ A1C1 self-baseline 귀인: ${TOTAL} run (NRPO_EP=$NRPO_EP) ════════"
START=$(date +%s)
worker 0 & worker 1 & worker 2 & worker 3 &
wait
echo "════════ self 귀인 완료. 경과 $(( ($(date +%s)-START)/60 ))분 ════════"
rm -f "$JOBS" "$LOCK"
