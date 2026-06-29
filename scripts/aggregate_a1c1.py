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
    ("a000_imp", 0.0, "improvement"),   # 귀인1: raw Δ, 이웃 없음
]


def load(method, run_id):
    """run_id 정확 일치 + per-seed 분리(run_id_s0/s1/s2) 디렉토리를 병합해 seed 수집."""
    base = RES / method
    if not base.exists():
        return None
    seeds = {}
    for d in sorted(base.glob(f"{run_id}*")):
        if d.name != run_id and not d.name.startswith(run_id + "_s"):
            continue
        j = d / "experiment_results.json"
        if j.exists():
            for v in json.loads(j.read_text()).values():
                seeds[int(v["seed"])] = v
    return list(seeds.values()) if seeds else None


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

    # ── 귀인: Δ의 출처가 이웃인가 일반 Δ-shaping인가 ──
    P("\n## 귀인 (Δ가 이웃 때문인가, 일반 Δ-shaping 때문인가)\n")
    def fin_ms(seeds):
        return ms([s["reduction_final"] for s in seeds]) if seeds else None
    self_imp = fin_ms(load("nrpo", "self_imp"))
    self_lv = fin_ms(load("nrpo", "self_lv"))
    selfep = fin_ms(load("nrpo", "selfep_lv"))         # 통제: episode-self, KL=0.1
    selfep_nokl = fin_ms(load("nrpo", "selfep_lv_nokl"))  # KL 격리: episode-self, KL=0
    best_nbr = cell_final.get("a050_imp")
    rows = [
        ("neighbor+Δ (a100_imp)", cell_final.get("a100_imp")),
        ("neighbor+Δ (a050_imp, 최적)", best_nbr),
        ("raw Δ, 이웃X (a000_imp)", cell_final.get("a000_imp")),
        ("self+Δ step (self_imp)", self_imp),
        ("self+level step (self_lv)", self_lv),
        ("self+level **episode** KL=0.1 (selfep_lv)", selfep),
        ("self+level episode **KL=0** (selfep_lv_nokl)", selfep_nokl),
        ("M²GRPO (episode self, KL없음, train_m2grpo)", mfin),
    ]
    P("| 셀 | final% |")
    P("|---|--------|")
    for name, v in rows:
        P(f"| {name} | {v[0]:.1f}±{v[1]:.1f} |" if v else f"| {name} | (대기) |")
    P("")
    a000i = cell_final.get("a000_imp")
    if a000i and best_nbr:
        P(f"- raw Δ(이웃X)={a000i[0]:.1f} vs neighbor+Δ 최적={best_nbr[0]:.1f} → 차이 {best_nbr[0]-a000i[0]:+.1f} "
          f"(클수록 이웃 기여↑, ~0이면 **Δ가 전부, 이웃 무의미**).")
    if self_imp and best_nbr:
        P(f"- self+Δ={self_imp[0]:.1f} vs neighbor+Δ 최적={best_nbr[0]:.1f} → 차이 {best_nbr[0]-self_imp[0]:+.1f} "
          f"(이웃이 self-baseline 대비 더 주는가).")
    if selfep and self_lv:
        P(f"- **KL통제 step vs episode**: step({self_lv[0]:.1f}) − episode({selfep[0]:.1f}) = "
          f"**{self_lv[0]-selfep[0]:+.1f}** (동일 코드·KL → 이게 순수 step-level 효과. 크면 step-level이 진짜 레버).")
    if selfep and mfin:
        P(f"- **KL artifact 점검**: episode-self KL통제({selfep[0]:.1f}) vs M²GRPO KL없음({mfin[0]:.1f}) = "
          f"{selfep[0]-mfin[0]:+.1f} (~0이면 KL 무관=M²GRPO 재현, 크면 KL/구현이 일부 설명).")
    if selfep and selfep_nokl:
        P(f"- **KL 격리 (결정)**: episode-self KL=0.1({selfep[0]:.1f}) − KL=0({selfep_nokl[0]:.1f}) = "
          f"**{selfep[0]-selfep_nokl[0]:+.1f}** = KL의 순수 효과 (동일 코드·advantage).")
    if selfep_nokl and mfin:
        P(f"- **train 잔차**: episode-self KL=0({selfep_nokl[0]:.1f}) vs M²GRPO({mfin[0]:.1f}) = {selfep_nokl[0]-mfin[0]:+.1f} "
          f"(KL 빼도 남는 train_nrpo vs train_m2grpo 차이; ~0이면 KL이 전부).")

    out = ROOT / "docs" / "a1c1-results.md"
    out.write_text("\n".join(lines) + "\n")
    print(f"\n→ 저장: {out}")


if __name__ == "__main__":
    main()
