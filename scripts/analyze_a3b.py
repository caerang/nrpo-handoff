"""A3b 분석 — Signal Degradation 학습-시점 인과 (β=0 vs β=0.1, N=5, 3 seeds).

train/{nbr_sigma,adv_std,grad_norm,log_std} + eval/formation_error 곡선을 추출해
"σ 붕괴 → adv_std·grad_norm noise 증폭 → eval drift, KL이 억제"를 정량화한다.

실행: docker compose run --rm swarm-grpo python scripts/analyze_a3b.py
"""
import glob, os
import numpy as np
from tensorboard.backend.event_processing.event_accumulator import EventAccumulator

RUNS = {
    "no-KL (beta=0)":  "results/nrpo/2026-06-22_10-49-38_a3b_nokl",
    "KL (beta=0.1)":   "results/nrpo/2026-06-22_10-49-38_a3b_kl01",
}
TRAIN_TAGS = ["train/nbr_sigma", "train/adv_std", "train/grad_norm", "train/log_std"]
EVAL_TAG = "eval/formation_error"


def load_seed(seed_dir):
    ev = sorted(glob.glob(os.path.join(seed_dir, "logs", "events*")))
    ea = EventAccumulator(ev[0]); ea.Reload()
    out = {}
    avail = ea.Tags()["scalars"]
    for t in TRAIN_TAGS + [EVAL_TAG]:
        if t in avail:
            xs = ea.Scalars(t)
            out[t] = (np.array([s.step for s in xs]), np.array([s.value for s in xs]))
    return out


def phase_mean(steps, vals, lo, hi):
    m = (steps >= lo) & (steps <= hi)
    return float(np.mean(vals[m])) if m.any() else float("nan")


def main():
    EARLY = (1, 200)      # 학습 초기 (σ 아직 큼)
    LATE = (800, 1000)    # 수렴 후 (σ 붕괴 구간)
    print(f"{'='*78}\nA3b training-time dynamics — early{EARLY} vs late{LATE} phase means (3-seed)\n{'='*78}")

    summary = {}
    for label, run in RUNS.items():
        seeds = sorted(glob.glob(os.path.join(run, "seed_*")))
        per = {t: {"early": [], "late": []} for t in TRAIN_TAGS}
        evdrift, evbest, evfinal = [], [], []
        logstd0, logstdT = [], []
        gradratio = []  # late/early grad_norm per seed
        advratio = []
        for sd in seeds:
            d = load_seed(sd)
            for t in TRAIN_TAGS:
                st, vv = d[t]
                per[t]["early"].append(phase_mean(st, vv, *EARLY))
                per[t]["late"].append(phase_mean(st, vv, *LATE))
            # log_std absolute drift
            st, vv = d["train/log_std"]
            logstd0.append(vv[0]); logstdT.append(vv[-1])
            # grad/adv late-over-early ratio (noise amplification signature)
            ge = phase_mean(*d["train/grad_norm"], *EARLY); gl = phase_mean(*d["train/grad_norm"], *LATE)
            gradratio.append(gl/ge if ge else float("nan"))
            ae = phase_mean(*d["train/adv_std"], *EARLY); al = phase_mean(*d["train/adv_std"], *LATE)
            advratio.append(al/ae if ae else float("nan"))
            # eval
            est, evv = d[EVAL_TAG]
            best = evv.min(); final = evv[-1]
            evbest.append(best); evfinal.append(final); evdrift.append(final - best)

        summary[label] = dict(per=per, evdrift=evdrift, evbest=evbest, evfinal=evfinal,
                              logstd0=logstd0, logstdT=logstdT, gradratio=gradratio, advratio=advratio)

        def ms(x): return f"{np.nanmean(x):.4f}±{np.nanstd(x):.4f}"
        print(f"\n### {label} ###")
        for t in TRAIN_TAGS:
            e = per[t]["early"]; l = per[t]["late"]
            print(f"  {t:18s}  early={ms(e)}   late={ms(l)}   late/early={np.nanmean(l)/np.nanmean(e):.2f}x")
        print(f"  log_std drift (start->end): {ms(logstd0)} -> {ms(logstdT)}")
        print(f"  grad_norm late/early ratio (per-seed mean): {ms(gradratio)}")
        print(f"  adv_std   late/early ratio (per-seed mean): {ms(advratio)}")
        print(f"  eval best (m): {ms(evbest)}   final (m): {ms(evfinal)}   drift (m): {ms(evdrift)}")

    # head-to-head
    print(f"\n{'='*78}\nHEAD-TO-HEAD (no-KL vs KL), late-phase {LATE}\n{'='*78}")
    nk, kl = summary["no-KL (beta=0)"], summary["KL (beta=0.1)"]
    for t in TRAIN_TAGS:
        a = np.nanmean(nk["per"][t]["late"]); b = np.nanmean(kl["per"][t]["late"])
        print(f"  {t:18s}  no-KL={a:.4f}   KL={b:.4f}   no-KL/KL={a/b:.2f}x")
    print(f"  eval drift (m)      no-KL={np.nanmean(nk['evdrift']):.4f}   KL={np.nanmean(kl['evdrift']):.4f}"
          f"   ratio={np.nanmean(nk['evdrift'])/np.nanmean(kl['evdrift']):.2f}x")
    print(f"  log_std end         no-KL={np.nanmean(nk['logstdT']):.4f}   KL={np.nanmean(kl['logstdT']):.4f}")


if __name__ == "__main__":
    main()
