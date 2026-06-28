#!/usr/bin/env python3
"""
Trend-test Phase 1 집계 + 추세 판정 (Phase 2).

N∈{5,10,20,50} sparse-grid(k=4) 국소관측에서 NRPO(global+KL) vs M²GRPO vs MAPPO(ref).
동일 footing(best%/final%/drift)으로 (method,N)별 3 seed 집계 후
(NRPO−M²GRPO) 격차의 부호·기울기로 사전등록 예측 P1·P2·P3 판정.

  best%  = reduction_best   (best.pt 시점 formation error 감소율)
  final% = reduction_final  (학습 종료 시점 감소율)
  drift  = best% − final%   (정점 대비 후퇴 = Signal Degradation 시그니처, 클수록 나쁨)

N=50 결과는 run_id N50 / N50_s1 / N50_s2 3개로 분산 → (method,N)별 병합해 읽는다.

출력: stdout 표 + docs/trend-phase1-results.md
"""
from __future__ import annotations
import json, os, statistics as st
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
RES = ROOT / "results" / "trend_phase1"
METHODS = ["nrpo", "m2grpo", "mappo"]
NS = [5, 10, 20, 50]
LABEL = {"nrpo": "NRPO(global+KL)", "m2grpo": "M²GRPO", "mappo": "MAPPO(ref)"}


def load_seeds(method: str, N: int) -> dict[int, dict]:
    """(method,N)의 모든 seed 결과를 run_id 분산을 병합해 수집."""
    run_ids = [f"N{N}"]
    if N == 50:
        run_ids += ["N50_s1", "N50_s2"]
    seeds: dict[int, dict] = {}
    for rid in run_ids:
        j = RES / method / rid / "experiment_results.json"
        if not j.exists():
            continue
        for v in json.loads(j.read_text()).values():
            seeds[int(v["seed"])] = v
    return seeds


def _final(v):  # NRPO=reduction_final, M²GRPO/MAPPO=reduction_pct (스키마 비대칭 흡수)
    return v.get("reduction_final", v.get("reduction_pct"))

def agg(method: str, N: int) -> dict | None:
    seeds = load_seeds(method, N)
    if not seeds:
        return None
    order = sorted(seeds)
    final = [_final(seeds[s]) for s in order]
    # best/drift는 NRPO만 기록(M²GRPO/MAPPO는 best.pt 미추적) → 있을 때만
    has_best = all("reduction_best" in seeds[s] for s in order)
    best  = [seeds[s]["reduction_best"] for s in order] if has_best else None
    drift = [b - f for b, f in zip(best, final)] if has_best else None
    npass = sum(seeds[s].get("passed", False) for s in order)

    def ms(x):
        return (st.mean(x), st.pstdev(x) if len(x) > 1 else 0.0)
    return {
        "n_seed": len(seeds), "npass": npass,
        "final": ms(final), "final_raw": final,
        "best": ms(best) if best else None, "best_raw": best,
        "drift": ms(drift) if drift else None, "drift_raw": drift,
    }


def main():
    data = {m: {N: agg(m, N) for N in NS} for m in METHODS}

    lines = []
    def P(s=""):
        print(s); lines.append(s)

    P("# Trend-test Phase 1 결과 — N-scan 추세 판정 (Phase 2)\n")
    P("**Primary = final%** (세 method 공통 = 학습종료 deterministic eval 감소율 = matched footing).")
    P("best%/drift는 **NRPO만 기록**(M²GRPO/MAPPO 스크립트는 best.pt 미추적) → NRPO 보조 지표로만 표기, ")
    P("M²GRPO drift 비교(P2)는 eval 곡선에서 별도 추출 필요(미실시, 아래 한계 참조).")
    P("각 셀 = mean±std (3 seed). N=50은 run_id N50/N50_s1/N50_s2 병합.\n")

    # ── 메서드별 표 ──
    for m in METHODS:
        P(f"## {LABEL[m]}\n")
        P("| N | final% | best% (NRPO만) | drift (NRPO만) | PASS(>50%) |")
        P("|---|--------|------|------|------|")
        for N in NS:
            a = data[m][N]
            if a is None:
                P(f"| {N} | — | — | — | — |"); continue
            fm, fs = a["final"]
            bcol = f"{a['best'][0]:.1f}±{a['best'][1]:.1f}" if a["best"] else "—"
            dcol = f"{a['drift'][0]:.1f}±{a['drift'][1]:.1f}" if a["drift"] else "—"
            P(f"| {N} | {fm:.1f}±{fs:.1f} | {bcol} | {dcol} | {a['npass']}/{a['n_seed']} |")
        P("")

    # ── (NRPO − M²GRPO) FINAL 격차 추세 (primary) ──
    P("## (NRPO − M²GRPO) **final%** 격차 추세  [+ = NRPO 유리] — PRIMARY\n")
    P("| N | NRPO final% | M²GRPO final% | Δfinal% | MAPPO final%(ref) |")
    P("|---|------|------|--------|------|")
    gap_final = {}
    for N in NS:
        n, g, mp = data["nrpo"][N], data["m2grpo"][N], data["mappo"][N]
        if not n or not g:
            P(f"| {N} | — | — | — | — |"); continue
        gf = n["final"][0] - g["final"][0]
        gap_final[N] = gf
        mpc = f"{mp['final'][0]:.1f}" if mp else "—"
        P(f"| {N} | {n['final'][0]:.1f} | {g['final'][0]:.1f} | {gf:+.1f} | {mpc} |")
    P("")

    # ── 사전등록 예측 판정 ──
    P("## 사전등록 예측 판정\n")
    xf = [gap_final[N] for N in NS if N in gap_final]
    mono_f = all(b >= a for a, b in zip(xf, xf[1:]))
    P(f"**P1 (PRIMARY)** — N↑서 (NRPO−M²GRPO) final% 격차가 NRPO 유리로 단조 증가:")
    P(f"  - Δfinal% 추세 (N=5→50): {['%+.1f'%v for v in xf]}")
    P(f"  - 단조증가={mono_f}, N=50 격차={xf[-1]:+.1f}")
    n50_win = (gap_final.get(50, -99) >= 0)
    P(f"  - **win 조건 (N=50서 NRPO final ≥ M²GRPO final): {n50_win}** → {'충족' if n50_win else '미충족'}")
    p1 = mono_f and xf[-1] > 0
    P(f"  - 판정: **{'지지' if p1 else ('부분' if xf[-1] > xf[0] else '기각')}**\n")

    # P2: NRPO drift만 (M²GRPO drift 미기록)
    dn = {N: data["nrpo"][N]["drift"][0] for N in NS if data["nrpo"][N] and data["nrpo"][N]["drift"]}
    P(f"**P2** — NRPO drift(best%−final%)가 large-N서도 낮게 유지(SD 억제):")
    P("  - NRPO drift: " + ", ".join(f"N{N}: {dn[N]:.1f}" for N in NS if N in dn))
    P("  - ⚠️ 한계: M²GRPO/MAPPO는 best.pt 미추적 → drift 직접 비교 불가(eval 곡선 추출은 후속).\n")

    # P3: M²GRPO final% seed-std가 N↑서 증가? (best 부재 → final-std proxy)
    gstd = [data["m2grpo"][N]["final"][1] for N in NS if data["m2grpo"][N]]
    p3 = all(b >= a for a, b in zip(gstd, gstd[1:]))
    P(f"**P3** — M²GRPO final% seed-std가 N↑서 증가(self-baseline 열화 신호, best 부재로 final-std proxy):")
    P(f"  - 단조={p3}, 값(N=5→50)={['%.1f'%v for v in gstd]}\n")

    out = ROOT / "docs" / "trend-phase1-results.md"
    out.write_text("\n".join(lines) + "\n")
    print(f"\n→ 저장: {out}")


if __name__ == "__main__":
    main()
