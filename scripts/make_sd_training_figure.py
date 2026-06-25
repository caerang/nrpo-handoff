"""fig_sd_train — A3b 학습-시점 Signal Degradation 그림 (정직 패널).

(a) eval formation error 궤적: KL은 낮게 유지, no-KL은 drift (best->final gap의 동역학).
(b) grad_norm 궤적: 두 config가 후반에 유사하게 상승 → "차이는 gradient 크기가 아니라 방향".
캡션 보조 수치(adv_std 평평 ~1.8 both, nbr_sigma는 KL이 더 붕괴)는 docs/a3b-results-analysis.md.

실행: docker compose run --rm swarm-grpo python scripts/make_sd_training_figure.py
출력: docs/paper-en/figs/fig_sd_train.pdf
"""
import glob, os
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from tensorboard.backend.event_processing.event_accumulator import EventAccumulator

RUNS = {
    "no-KL ($\\beta{=}0$)": ("results/nrpo/2026-06-22_10-49-38_a3b_nokl", "#d1495b"),
    "KL ($\\beta{=}0.1$)":  ("results/nrpo/2026-06-22_10-49-38_a3b_kl01", "#2e6fa7"),
}
OUT = "docs/paper-en/figs/fig_sd_train.pdf"


def load_tag(seed_dir, tag):
    ev = sorted(glob.glob(os.path.join(seed_dir, "logs", "events*")))
    ea = EventAccumulator(ev[0]); ea.Reload()
    xs = ea.Scalars(tag)
    return np.array([s.step for s in xs]), np.array([s.value for s in xs])


def stack_seeds(run, tag, smooth=None):
    """3 seed를 공통 step에 정렬해 mean/std 반환. smooth=rolling window(odd)."""
    curves = []
    steps_ref = None
    for sd in sorted(glob.glob(os.path.join(run, "seed_*"))):
        st, vv = load_tag(sd, tag)
        if smooth:
            k = smooth
            vv = np.convolve(vv, np.ones(k) / k, mode="same")
        if steps_ref is None:
            steps_ref = st
        # 길이 정렬 (동일 step 가정; 안전하게 최소 길이로 자름)
        n = min(len(steps_ref), len(st))
        curves.append(vv[:n])
        steps_ref = steps_ref[:n]
    M = np.vstack([c[:len(steps_ref)] for c in curves])
    return steps_ref, M.mean(0), M.std(0)


def main():
    fig, (axA, axB) = plt.subplots(1, 2, figsize=(7.2, 2.7))

    # ---- Panel (a): eval formation error 궤적 ----
    for label, (run, color) in RUNS.items():
        s, m, sd = stack_seeds(run, "eval/formation_error")
        axA.plot(s, m, color=color, lw=1.8, label=label)
        axA.fill_between(s, m - sd, m + sd, color=color, alpha=0.18, lw=0)
    axA.set_xlabel("Training episode")
    axA.set_ylabel("Eval formation error (m)")
    axA.set_title("(a) Eval error: KL holds, no-KL drifts", fontsize=9)
    axA.legend(fontsize=8, loc="upper right", frameon=False)
    axA.grid(alpha=0.25)
    axA.set_ylim(bottom=0)

    # ---- Panel (b): grad_norm 궤적 (양쪽 유사 상승) ----
    W = 25
    for label, (run, color) in RUNS.items():
        s, m, sd = stack_seeds(run, "train/grad_norm", smooth=W)
        # rolling-mean 경계 artifact 제거 (양 끝 half-window 절단)
        h = W // 2
        s, m, sd = s[h:-h], m[h:-h], sd[h:-h]
        axB.plot(s, m, color=color, lw=1.6, label=label)
        axB.fill_between(s, m - sd, m + sd, color=color, alpha=0.15, lw=0)
    axB.set_xlabel("Training episode")
    axB.set_ylabel("Gradient norm (smoothed)")
    axB.set_title("(b) Grad norm: similar in both\n(difference is directional, not magnitude)", fontsize=9)
    axB.legend(fontsize=8, loc="upper left", frameon=False)
    axB.grid(alpha=0.25)
    axB.set_ylim(bottom=0)

    fig.tight_layout()
    os.makedirs(os.path.dirname(OUT), exist_ok=True)
    fig.savefig(OUT, bbox_inches="tight")
    print(f"saved {OUT}")

    # 보조 수치(캡션용) 콘솔 출력
    for label, (run, _) in RUNS.items():
        s, m, _ = stack_seeds(run, "train/adv_std")
        late = m[s >= 800].mean()
        s2, m2, _ = stack_seeds(run, "train/nbr_sigma")
        late2 = m2[s2 >= 800].mean()
        print(f"  {label}: late adv_std={late:.3f}, late nbr_sigma={late2:.4f}")


if __name__ == "__main__":
    main()
