#!/usr/bin/env python3
"""A1+C1 ablation 집계 + 판정 — docs/a1c1-cheaptest-plan.md §D.

V N=5 (α×signal) ablation: matched footing=final%. NRPO는 best%/drift도 기록.
판정 P-A1(α<1>현NRPO) / P-C1(Δ≥level) / P-best(M²GRPO parity).
"""
from __future__ import annotations
import json, statistics as st
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
RES = ROOT / "results" / "a1c1"
# (run_id, alpha, signal)
CELLS = [
    ("a100_lv", 1.0, "level"), ("a075_lv", 0.75, "level"), ("a050_lv", 0.5, "level"),
    ("a100_imp", 1.0, "improvement"), ("a075_imp", 0.75, "improvement"),
    ("a050_imp", 0.5, "improvement"), ("a000_lv", 0.0, "level"),
]


def load(method, run_id):
    j = RES / method / run_id / "experiment_results.json"
    if not j.exists():
        return None
    return [v for v in json.loads(j.read_text()).values()]


def ms(xs):
    return (st.mean(xs), st.pstdev(xs) if len(xs) > 1 else 0.0)


def main():
    lines = []
    def P(s=""):
        print(s); lines.append(s)

    P("# A1+C1 ablation 결과 — V-formation N=5 (Phase 2 판정)\n")
    P("matched footing = **final%**. NRPO는 best%/drift(=best−final) 부수 기록. mean±std(3 seed).\n")

    # NRPO 셀
    cell_final = {}
    P("| run_id | α | signal | final% | best% | drift |")
    P("|---|---|---|--------|-------|-------|")
    for rid, a, sig in CELLS:
        seeds = load("nrpo", rid)
        if not seeds:
            P(f"| {rid} | {a} | {sig} | — | — | — |"); continue
        fin = [s["reduction_final"] for s in seeds]
        best = [s["reduction_best"] for s in seeds]
        drift = [b - f for b, f in zip(best, fin)]
        cell_final[rid] = ms(fin)
        fm, fs = ms(fin); bm, bs = ms(best); dm, ds = ms(drift)
        P(f"| {rid} | {a} | {sig} | {fm:.1f}±{fs:.1f} | {bm:.1f}±{bs:.1f} | {dm:.1f}±{ds:.1f} |")

    # M²GRPO 기준
    m = load("m2grpo", "N5")
    mfin = ms([s["reduction_pct"] for s in m]) if m else None
    if mfin:
        P(f"| **m2grpo N5** | – | – | **{mfin[0]:.1f}±{mfin[1]:.1f}** | – | – |")
    P("")

    # ── 판정 ──
    ctrl = cell_final.get("a100_lv")   # 현재 NRPO (α=1, level)
    P("## 사전등록 판정\n")
    if ctrl:
        P(f"기준점: 현재 NRPO(a100_lv) final% = **{ctrl[0]:.1f}±{ctrl[1]:.1f}**, "
          f"M²GRPO = **{mfin[0]:.1f}±{mfin[1]:.1f}**\n")

        # P-A1: α<1 (level)이 현 NRPO 초과?
        P("**P-A1** (α<1 level이 현 NRPO 초과 = 부분 common 복원 효과):")
        for rid in ("a075_lv", "a050_lv", "a000_lv"):
            if rid in cell_final:
                d = cell_final[rid][0] - ctrl[0]
                P(f"  - {rid}: {cell_final[rid][0]:.1f}  (Δ vs 현NRPO {d:+.1f})")
        P("")
        # P-C1: Δ(improvement)가 같은 α의 level 이상?
        P("**P-C1** (Δ improvement ≥ level, 동일 α):")
        for a_tag in ("a100", "a075", "a050"):
            lv, im = cell_final.get(f"{a_tag}_lv"), cell_final.get(f"{a_tag}_imp")
            if lv and im:
                P(f"  - α={a_tag}: imp {im[0]:.1f} vs lv {lv[0]:.1f}  (Δ {im[0]-lv[0]:+.1f})")
        P("")
        # P-best: 최적 셀 vs M²GRPO parity?
        best_rid = max(cell_final, key=lambda k: cell_final[k][0])
        bf = cell_final[best_rid]
        gap = bf[0] - mfin[0]
        P(f"**P-best** (최적 셀 vs M²GRPO parity):")
        P(f"  - 최적 셀 = **{best_rid}** final% {bf[0]:.1f}±{bf[1]:.1f}")
        P(f"  - M²GRPO {mfin[0]:.1f}±{mfin[1]:.1f}  → Δ(best−M²GRPO) = **{gap:+.1f}**")
        parity = abs(gap) <= max(bf[1], mfin[1])
        P(f"  - parity(차이 ≤ seed std): **{parity}** | 최적이 현NRPO 초과: **{bf[0] > ctrl[0]}**")

    out = ROOT / "docs" / "a1c1-results.md"
    out.write_text("\n".join(lines) + "\n")
    print(f"\n→ 저장: {out}")


if __name__ == "__main__":
    main()
