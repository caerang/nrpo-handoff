#!/usr/bin/env python3
"""외란 cheap-test 집계 + 이중해리 판정.

λ∈{0,2} × {neighbor(σ=global)/self(step)/M²GRPO}. matched footing=final%.
예측: λ=0 neighbor 무이득; λ=2 neighbor robust(외란 상쇄) > self/M²GRPO(swamp).
"""
from __future__ import annotations
import json, statistics as st
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
RES = ROOT / "results" / "disturbance"
# method: (label, dir, run_id λ0, run_id λ2)
METHODS = [
    ("neighbor (σ=global)", "nrpo",   "d0_nbr",  "d2_nbr"),
    ("self (step)",         "nrpo",   "d0_self", "d2_self"),
    ("M²GRPO",              "m2grpo", "d0_m2",   "d2_m2"),
]

def finals(d, rid):
    j = RES / d / rid / "experiment_results.json"
    if not j.exists():
        return None
    xs = [v.get("reduction_final", v.get("reduction_pct")) for v in json.loads(j.read_text()).values()]
    return (st.mean(xs), st.pstdev(xs) if len(xs) > 1 else 0.0, xs)

def main():
    lines = []
    def P(s=""):
        print(s); lines.append(s)

    P("# 외란 cheap-test 결과 — 이중해리 판정\n")
    P("matched footing=final%(eval formation error 감소, 외란 무관). mean±std(3 seed).\n")
    P("| method | λ=0 | λ=2 | Δ(λ2−λ0) |")
    P("|---|------|------|------|")
    data = {}
    for label, d, r0, r2 in METHODS:
        f0, f2 = finals(d, r0), finals(d, r2)
        data[label] = (f0, f2)
        if f0 and f2:
            P(f"| {label} | {f0[0]:.1f}±{f0[1]:.1f} | {f2[0]:.1f}±{f2[1]:.1f} | {f2[0]-f0[0]:+.1f} |")
        else:
            P(f"| {label} | {'?' if not f0 else f'{f0[0]:.1f}'} | {'?' if not f2 else f'{f2[0]:.1f}'} | — |")
    P("")

    nbr, slf, m2 = data["neighbor (σ=global)"], data["self (step)"], data["M²GRPO"]
    P("## 판정\n")
    # λ=0: neighbor 무이득 확인
    if nbr[0] and slf[0] and m2[0]:
        P(f"**λ=0 (대조)**: neighbor {nbr[0][0]:.1f} vs self {slf[0][0]:.1f} vs M²GRPO {m2[0][0]:.1f} "
          f"→ neighbor 무이득(또는 열세) 예상 확인: {nbr[0][0] <= max(slf[0][0], m2[0][0]) + 2}")
    # λ=2: neighbor 우위
    if nbr[1] and slf[1] and m2[1]:
        win_self = nbr[1][0] - slf[1][0]
        win_m2 = nbr[1][0] - m2[1][0]
        P(f"**λ=2 (외란)**: neighbor {nbr[1][0]:.1f} vs self {slf[1][0]:.1f} (Δ{win_self:+.1f}) "
          f"vs M²GRPO {m2[1][0]:.1f} (Δ{win_m2:+.1f})")
        P(f"  - neighbor가 self·M²GRPO 둘 다 초과: **{win_self > 0 and win_m2 > 0}**")
    # robustness: Δ(λ2−λ0)
    if all(data[k][0] and data[k][1] for k in data):
        P("\n**robustness Δ(λ2−λ0)** (0=외란 무영향, 음수=degrade):")
        for label in data:
            f0, f1 = data[label]
            P(f"  - {label}: {f1[0]-f0[0]:+.1f}")
        dn = nbr[1][0]-nbr[0][0]; ds = slf[1][0]-slf[0][0]; dm = m2[1][0]-m2[0][0]
        dissoc = (abs(dn) < abs(ds)) and (abs(dn) < abs(dm)) and (nbr[1][0] > slf[1][0]) and (nbr[1][0] > m2[1][0])
        P(f"\n**이중해리 성립** (neighbor robust + λ=2서 우위): **{dissoc}**")

    out = ROOT / "docs" / "disturbance-results.md"
    out.write_text("\n".join(lines) + "\n")
    print(f"\n→ 저장: {out}")

if __name__ == "__main__":
    main()
