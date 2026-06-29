#!/usr/bin/env python3
"""포스터용 N-scan 추세 그림 — trend_phase1 결과에서 NRPO vs M²GRPO final% (mean±std) vs N.

핵심 메시지: NRPO가 모든 N에서 M²GRPO에 뒤지고, N↑서 좁혀지지 않는다(스케일이 구원 못 함).
저장: docs/poster-en/figs/fig_nscan.pdf
"""
import json, statistics as st
from pathlib import Path
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

ROOT = Path(__file__).resolve().parent.parent
RES = ROOT / "results" / "trend_phase1"
NS = [5, 10, 20, 50]


def load_final(method, N):
    """run_id N{N} + per-seed 분리(N{N}_s*) 병합 → final% 리스트."""
    base = RES / method
    seeds = {}
    for d in sorted(base.glob(f"N{N}*")):
        if d.name != f"N{N}" and not d.name.startswith(f"N{N}_s"):
            continue
        j = d / "experiment_results.json"
        if j.exists():
            for v in json.loads(j.read_text()).values():
                seeds[int(v["seed"])] = v.get("reduction_final", v.get("reduction_pct"))
    xs = list(seeds.values())
    return st.mean(xs), (st.pstdev(xs) if len(xs) > 1 else 0.0)


fig, ax = plt.subplots(figsize=(5.0, 3.4))
for method, label, color, mk in [
    ("m2grpo", "M$^2$GRPO (episode self-baseline)", "#2980b9", "o"),
    ("nrpo",   "NRPO (neighbor-relative)",          "#e74c3c", "s"),
]:
    means, stds = zip(*[load_final(method, N) for N in NS])
    ax.errorbar(NS, means, yerr=stds, marker=mk, color=color, label=label,
                linewidth=2, markersize=7, capsize=3)

ax.set_xscale("log")
ax.set_xticks(NS); ax.set_xticklabels([str(n) for n in NS])
ax.set_xlabel("Number of agents  $N$  (sparse local graph)")
ax.set_ylabel("Final formation-error\nreduction (%)")
ax.grid(True, alpha=0.3)
ax.legend(fontsize=8, loc="lower right")
# 격차가 안 좁혀짐을 강조하는 음영
ax.fill_between(NS, [load_final("nrpo", N)[0] for N in NS],
                [load_final("m2grpo", N)[0] for N in NS],
                color="gray", alpha=0.12)
ax.set_title("Scaling $N$ does not close the gap", fontsize=10)
plt.tight_layout()
out = ROOT / "docs" / "poster-en" / "figs" / "fig_nscan.pdf"
plt.savefig(out, bbox_inches="tight")
print(f"saved {out}")
# 콘솔에 수치도 출력
for N in NS:
    n_m, n_s = load_final("nrpo", N); m_m, m_s = load_final("m2grpo", N)
    print(f"  N={N:2d}: NRPO {n_m:.1f}±{n_s:.1f} | M2GRPO {m_m:.1f}±{m_s:.1f} | Δ={n_m-m_m:+.1f}")
