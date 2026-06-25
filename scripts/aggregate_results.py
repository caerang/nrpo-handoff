"""A2: Unified best/final/last-window/drift re-aggregation across all algorithms.

Problem (A2 in docs/experiment-plan-section-A.md): NRPO runs store best+final in
experiment_results.json, but MAPPO/M2GRPO store only final (reduction_pct). Reporting
NRPO-best vs baseline-final is an unfair, cherry-picked footing.

Fix: recompute *every* metric for *every* algorithm from the SAME source — the
tensorboard `eval/formation_error` curve — so best/final/last-window are on one footing.
JSON values are loaded only to cross-check (smoke test).

No retraining. Outputs:
  docs/result_summary.md   — per-run aggregate table + per-seed table + cross-check
  docs/result_summary.csv  — per-seed rows (machine-readable)

Run:
  docker compose run --rm swarm-grpo python scripts/aggregate_results.py
"""
from __future__ import annotations

import csv
import glob
import json
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)) + "/..")

import numpy as np
from tensorboard.backend.event_processing.event_accumulator import EventAccumulator

# ── run registry: (label, algo, N, path, note) ────────────────────────────────
REGISTRY = [
    dict(label="MAPPO",          algo="MAPPO",  N=5, path="results/mappo/2026-05-22_15-36-06-mappo", note="50k steps (500ep, single env)"),
    dict(label="M2GRPO",         algo="M2GRPO", N=5, path="results/m2grpo/2026-05-22_15-36-06",      note="1M steps (G=10)"),
    dict(label="NRPO no-KL",     algo="NRPO",   N=5, path="results/nrpo/2026-05-26_15-03-48",        note="beta=0, 1500ep"),
    dict(label="NRPO+KL=.01",    algo="NRPO",   N=5, path="results/nrpo/2026-05-26_17-30-07",        note="beta=0.01"),
    dict(label="NRPO+KL=.1",     algo="NRPO",   N=5, path="results/nrpo/2026-05-27_17-40-22",        note="beta=0.1 (대표)"),
    dict(label="NRPO+KL=.1 N=3", algo="NRPO",   N=3, path="results/nrpo/2026-05-27_19-22-48",        note="beta=0.1"),
    dict(label="NRPO+KL=.1 N=7", algo="NRPO",   N=7, path="results/nrpo/2026-06-15_10-46-21",        note="beta=0.1"),
]
LASTWIN_K = 3          # last-window = mean of last K eval points
PASS_THRESHOLD = 50.0  # % reduction (보조 지표)


def load_eval_curve(seed_dir):
    files = sorted(glob.glob(f"{seed_dir}/logs/events*"))
    if not files:
        return None, None
    ea = EventAccumulator(files[0])
    ea.Reload()
    if "eval/formation_error" not in ea.Tags().get("scalars", []):
        return None, None
    s = ea.Scalars("eval/formation_error")
    return np.array([x.step for x in s], dtype=float), np.array([x.value for x in s], dtype=float)


def seed_metrics(steps, vals, k=LASTWIN_K):
    """All metrics from one eval curve — unified footing for every algorithm."""
    init = float(vals[0])                       # step 0 == random-policy eval
    final = float(vals[-1])
    mask = steps > 0
    masked = np.where(mask, vals, np.inf)
    bi = int(np.argmin(masked))
    best, best_step = float(vals[bi]), int(steps[bi])
    lastwin = float(np.mean(vals[-k:]))
    red = lambda x: (init - x) / init * 100.0 if init > 0 else float("nan")
    return dict(
        init=init, best=best, best_step=best_step, final=final, lastwin=lastwin,
        red_best=red(best), red_final=red(final), red_lastwin=red(lastwin),
        drift=final - best, drift_red=red(best) - red(final),
    )


def load_json(path):
    f = os.path.join(path, "experiment_results.json")
    return json.load(open(f)) if os.path.exists(f) else {}


def ms(arr):
    a = np.array(arr, dtype=float)
    return float(np.mean(a)), float(np.std(a))


def fmt(mean, std, dp=3):
    return f"{mean:.{dp}f}±{std:.{dp}f}"


def main():
    per_seed_rows = []     # for CSV + per-seed table
    agg_rows = []          # for aggregate table
    crosscheck = []        # smoke-test notes

    for run in REGISTRY:
        seeds_found, sm = [], []
        for sd in (0, 1, 2):
            seed_dir = os.path.join(run["path"], f"seed_{sd}")
            steps, vals = load_eval_curve(seed_dir)
            if steps is None:
                continue
            m = seed_metrics(steps, vals)
            m.update(seed=sd, n_evals=len(steps), last_step=int(steps[-1]))
            sm.append(m)
            seeds_found.append(sd)
            per_seed_rows.append({**{k: run[k] for k in ("label", "algo", "N")}, **m})

        if not sm:
            crosscheck.append(f"- ⚠️ **{run['label']}**: eval 곡선 없음 ({run['path']})")
            continue

        # cross-check vs JSON (NRPO runs have reduction_best/reduction_final)
        js = load_json(run["path"])
        cc = []
        for m in sm:
            j = js.get(str(m["seed"]), {})
            if "reduction_best" in j:
                d = abs(j["reduction_best"] - m["red_best"])
                if d > 1.0:
                    cc.append(f"seed{m['seed']} red_best JSON {j['reduction_best']:.1f} vs curve {m['red_best']:.1f} (Δ{d:.1f})")
            if "reduction_final" in j:
                d = abs(j["reduction_final"] - m["red_final"])
                if d > 1.0:
                    cc.append(f"seed{m['seed']} red_final Δ{d:.1f}")
            if "reduction_pct" in j:  # MAPPO/M2GRPO final-only
                d = abs(j["reduction_pct"] - m["red_final"])
                if d > 1.0:
                    cc.append(f"seed{m['seed']} reduction_pct JSON {j['reduction_pct']:.1f} vs curve red_final {m['red_final']:.1f} (Δ{d:.1f})")
        status = "✅ JSON 일치" if not cc else "⚠️ " + "; ".join(cc)
        crosscheck.append(f"- **{run['label']}** (seeds {seeds_found}): {status}")

        agg = dict(label=run["label"], algo=run["algo"], N=run["N"], note=run["note"],
                   n_seeds=len(sm), last_step=sm[0]["last_step"])
        for key in ("init", "best", "final", "lastwin", "drift",
                    "red_best", "red_final", "red_lastwin", "drift_red"):
            agg[key] = ms([m[key] for m in sm])
        agg["pass_best"] = int(sum(m["red_best"] > PASS_THRESHOLD for m in sm))
        agg["pass_final"] = int(sum(m["red_final"] > PASS_THRESHOLD for m in sm))
        agg_rows.append(agg)

    _write_csv(per_seed_rows)
    _write_md(agg_rows, per_seed_rows, crosscheck)
    print(f"[aggregate_results] {len(agg_rows)} runs, {len(per_seed_rows)} seed-rows")
    print("  → docs/result_summary.md, docs/result_summary.csv")


def _write_csv(rows):
    if not rows:
        return
    cols = ["label", "algo", "N", "seed", "init", "best", "best_step", "final",
            "lastwin", "red_best", "red_final", "red_lastwin", "drift", "drift_red",
            "n_evals", "last_step"]
    with open("docs/result_summary.csv", "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=cols, extrasaction="ignore")
        w.writeheader()
        for r in rows:
            w.writerow({k: (round(v, 4) if isinstance(v, float) else v) for k, v in r.items()})


def _write_md(agg, per_seed, crosscheck):
    L = []
    L.append("# 결과 재집계 (A2): Best/Final/Last-window/Drift 통일 footing\n")
    L.append("> 자동 생성: `scripts/aggregate_results.py`. **모든 지표를 동일 소스(tensorboard `eval/formation_error` 곡선)에서 재계산** "
             "하여 best/final/last-window를 한 기준으로 맞춤. JSON은 cross-check에만 사용(재학습 0).\n")
    L.append(f"- **Best** = eval 곡선의 최저점(step>0), **Final** = 마지막 eval, "
             f"**Last-window** = 마지막 {LASTWIN_K}개 eval 평균, **Drift** = Final−Best (m).")
    L.append(f"- **Reduction%** = (Init−X)/Init×100. **PASS** = reduction>{PASS_THRESHOLD:.0f}% 시드 수 (보조 지표).")
    L.append("- ⚠️ MAPPO는 50k(500ep), 그 외 1M(1000ep~) — env-step 예산이 다름(A1에서 통일). best/final/lastwin *기준*은 이제 동일.\n")

    # aggregate table — errors (m)
    L.append("## 1. 알고리즘별 집계 (formation error, m, mean±std)\n")
    L.append("| Run | N | Init | Best | Last-win | Final | Drift(F−B) | budget |")
    L.append("|-----|--:|------|------|----------|-------|-----------|--------|")
    for a in agg:
        L.append(f"| {a['label']} | {a['N']} | {fmt(*a['init'])} | {fmt(*a['best'])} | "
                 f"{fmt(*a['lastwin'])} | {fmt(*a['final'])} | {fmt(*a['drift'])} | {a['note']} |")

    # aggregate table — reductions (%)
    L.append("\n## 2. 알고리즘별 감소율 (%, mean±std) + PASS(보조)\n")
    L.append("| Run | N | Best red. | Last-win red. | Final red. | Drift gap(pp) | PASS best | PASS final |")
    L.append("|-----|--:|-----------|---------------|------------|---------------|:---------:|:----------:|")
    for a in agg:
        L.append(f"| {a['label']} | {a['N']} | {fmt(*a['red_best'],dp=1)} | {fmt(*a['red_lastwin'],dp=1)} | "
                 f"{fmt(*a['red_final'],dp=1)} | {fmt(*a['drift_red'],dp=1)} | {a['pass_best']}/{a['n_seeds']} | {a['pass_final']}/{a['n_seeds']} |")

    # per-seed detail
    L.append("\n## 3. 시드별 상세\n")
    L.append("| Run | N | seed | Init | Best (ep) | Final | Last-win | Drift | Best red. | Final red. |")
    L.append("|-----|--:|:----:|------|-----------|-------|----------|-------|-----------|------------|")
    for r in per_seed:
        L.append(f"| {r['label']} | {r['N']} | {r['seed']} | {r['init']:.3f} | "
                 f"{r['best']:.3f} ({r['best_step']}) | {r['final']:.3f} | {r['lastwin']:.3f} | "
                 f"{r['drift']:.3f} | {r['red_best']:.1f} | {r['red_final']:.1f} |")

    # cross-check
    L.append("\n## 4. Cross-check (smoke test: 곡선 재계산 vs 저장된 JSON)\n")
    L += crosscheck
    L.append("\n> Δ>1%p면 경고. NRPO best는 곡선 min과 JSON `reduction_best`가 일치해야 정상. "
             "MAPPO/M²GRPO는 JSON에 `reduction_pct`(final)만 있어 곡선 red_final과 대조.")

    os.makedirs("docs", exist_ok=True)
    with open("docs/result_summary.md", "w") as f:
        f.write("\n".join(L) + "\n")


if __name__ == "__main__":
    main()
