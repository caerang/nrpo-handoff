"""Generate the three paper figures from real logs and checkpoints.

Outputs (vector PDF) into docs/paper-en/figs/ (copied to paper-ko/figs/):
  fig_sd.pdf      Signal Degradation: (a) neighbor reward std vs formation error
                  (from best.pt rollouts), (b) eval error drift no-KL vs KL=0.1.
  fig_curves.pdf  N=5 learning curves (NRPO+KL, M2GRPO, MAPPO) + KL-ablation inset.
  fig_nsize.pdf   Neighborhood-size scan: (a) best reduction vs N with threshold,
                  (b) best-to-final gap (drift) vs N.
"""
import glob
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)) + "/..")

import numpy as np
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.ticker import MultipleLocator
from tensorboard.backend.event_processing.event_accumulator import EventAccumulator

import torch
from src.envs import VFormationEnv
from src.algorithms.nrpo import NRPO, make_neighbor_graph

plt.rcParams.update({
    "font.size": 9,
    "axes.titlesize": 9,
    "axes.labelsize": 9,
    "legend.fontsize": 7.5,
    "xtick.labelsize": 8,
    "ytick.labelsize": 8,
    "axes.grid": True,
    "grid.alpha": 0.3,
    "grid.linewidth": 0.5,
    "figure.dpi": 150,
    "savefig.bbox": "tight",
    "pdf.fonttype": 42,
})

C = {"nrpo": "#1f77b4", "m2grpo": "#d62728", "mappo": "#2ca02c",
     "kl0": "#999999", "kl01": "#ff7f0e", "kl1": "#1f77b4"}

OUT_EN = "docs/paper-en/figs"
OUT_KO = "docs/paper-ko/figs"
os.makedirs(OUT_EN, exist_ok=True)
os.makedirs(OUT_KO, exist_ok=True)


# ──────────────────────────────────────────────────────────────────────────────
# helpers
# ──────────────────────────────────────────────────────────────────────────────
def load_scalar(logdir, tag):
    files = sorted(glob.glob(f"{logdir}/events*"))
    if not files:
        return None, None
    ea = EventAccumulator(files[0])
    ea.Reload()
    if tag not in ea.Tags().get("scalars", []):
        return None, None
    s = ea.Scalars(tag)
    return np.array([x.step for x in s]), np.array([x.value for x in s])


def seed_mean(run_dir, tag, seeds=(0, 1, 2)):
    """Mean +/- std of a scalar across seeds, aligned on the common step grid."""
    curves = []
    ref_steps = None
    for sd in seeds:
        steps, vals = load_scalar(f"{run_dir}/seed_{sd}/logs", tag)
        if steps is None:
            continue
        if ref_steps is None:
            ref_steps = steps
        # align: interpolate onto ref_steps if needed
        if len(steps) != len(ref_steps) or not np.array_equal(steps, ref_steps):
            vals = np.interp(ref_steps, steps, vals)
        curves.append(vals)
    if not curves:
        return None, None, None
    arr = np.vstack(curves)
    return ref_steps, arr.mean(0), arr.std(0)


# ──────────────────────────────────────────────────────────────────────────────
# Figure 1 — Signal Degradation
# ──────────────────────────────────────────────────────────────────────────────
def rollout_sigma_vs_error(ckpt_path, n_agents, n_eps=40):
    """Run deterministic rollouts; collect (per-step formation error, mean neighbor
    reward std) pairs. Neighbor std uses the full graph (each agent's neighbors =
    all others), matching compute_nrpo_advantages."""
    env = VFormationEnv(n_agents=n_agents, max_steps=100, seed=0)
    obs0 = env.reset(seed=0)
    obs_dim = len(obs0[0])
    act_dim = 2
    graph = make_neighbor_graph(n_agents, "full")
    agent = NRPO(obs_dim, act_dim, n_agents, graph, kl_coeff=0.0, device="cpu")
    agent.load(ckpt_path)

    fes, sigmas = [], []
    for ep in range(n_eps):
        obs = env.reset(seed=5000 + ep)
        for _ in range(env.max_steps):
            actions = agent.get_deterministic_actions(obs)
            obs, rewards, dones, infos = env.step(actions)
            r = np.array([rewards[i] for i in range(n_agents)])      # [N]
            # per-agent neighbor std over full graph, then mean over agents
            sig_i = [r[np.where(graph[i] > 0)[0]].std() for i in range(n_agents)]
            fe = np.mean([infos[i]["formation_error"] for i in range(n_agents)])
            fes.append(fe)
            sigmas.append(float(np.mean(sig_i)))
            if all(dones.values()):
                break
    return np.array(fes), np.array(sigmas)


def fig_signal_degradation():
    print("[fig_sd] computing neighbor-std vs error from best.pt ...")
    fe, sig = rollout_sigma_vs_error(
        "results/nrpo/2026-05-27_17-40-22/seed_0/checkpoints/best.pt", n_agents=5)

    # binned mean of sigma vs formation error
    nb = 12
    edges = np.linspace(fe.min(), fe.max(), nb + 1)
    centers = 0.5 * (edges[:-1] + edges[1:])
    bm = np.full(nb, np.nan)
    for k in range(nb):
        m = (fe >= edges[k]) & (fe < edges[k + 1])
        if m.sum() > 2:
            bm[k] = sig[m].mean()

    fig, (axa, axb) = plt.subplots(2, 1, figsize=(3.3, 4.4))

    # Panel (a)
    axa.scatter(fe, sig, s=5, alpha=0.18, color=C["nrpo"], edgecolors="none",
                rasterized=True)
    ok = ~np.isnan(bm)
    axa.plot(centers[ok], bm[ok], "-o", color="#08306b", ms=3.5, lw=1.6,
             label="binned mean")
    axa.set_xlabel("Formation error (m)")
    axa.set_ylabel(r"Neighbor reward std $\sigma^{\mathcal{N}(i)}$")
    axa.set_title("(a) Reward variance collapses as formation improves")
    axa.set_ylim(bottom=0)
    axa.legend(loc="upper left", frameon=False)
    # annotate collapse region
    axa.axvspan(fe.min(), fe.min() + 0.12 * (fe.max() - fe.min()),
                color="#fdd", alpha=0.5, zorder=0)
    axa.annotate(r"$\sigma\!\to\!0$" "\n(advantage = noise)",
                 xy=(centers[ok][0], bm[ok][0]),
                 xytext=(0.30, 0.30), textcoords="axes fraction",
                 fontsize=7, ha="left",
                 arrowprops=dict(arrowstyle="->", lw=0.8, color="#444"))

    # Panel (b): eval error drift, no-KL vs KL=0.1 (mean over seeds)
    st0, m0, s0 = seed_mean("results/nrpo/2026-05-22_11-31-02", "eval/formation_error")
    st1, m1, s1 = seed_mean("results/nrpo/2026-05-27_17-40-22", "eval/formation_error")
    axb.plot(st0, m0, color=C["kl0"], lw=1.8, label=r"NRPO no KL ($\beta=0$)")
    axb.fill_between(st0, m0 - s0, m0 + s0, color=C["kl0"], alpha=0.15)
    axb.plot(st1, m1, color=C["kl1"], lw=1.8, label=r"NRPO + KL ($\beta=0.1$)")
    axb.fill_between(st1, m1 - s1, m1 + s1, color=C["kl1"], alpha=0.15)
    # annotate the residual end gap (no-KL stays higher -> drift not corrected)
    xe = st0[-1]
    y0, y1 = m0[-1], m1[-1]
    axb.annotate("", xy=(xe, y0), xytext=(xe, y1),
                 arrowprops=dict(arrowstyle="<->", lw=1.0, color="#b30000"))
    axb.text(xe - 30, 0.5 * (y0 + y1), "drift\ngap", fontsize=7, color="#b30000",
             ha="right", va="center")
    axb.set_xlabel("Training episode")
    axb.set_ylabel("Eval formation error (m)")
    axb.set_title("(b) KL keeps the policy at lower error")
    axb.set_xlim(right=xe + 60)
    axb.legend(loc="lower left", frameon=False)

    fig.tight_layout(pad=0.4)
    for out in (OUT_EN, OUT_KO):
        fig.savefig(f"{out}/fig_sd.pdf", dpi=150)
    plt.close(fig)
    print("[fig_sd] done.")


# ──────────────────────────────────────────────────────────────────────────────
# Figure 2 — N=5 learning curves + KL ablation inset
# ──────────────────────────────────────────────────────────────────────────────
def fig_learning_curves():
    print("[fig_curves] building ...")
    fig, ax = plt.subplots(figsize=(3.4, 2.7))

    runs = [
        ("results/nrpo/2026-05-27_17-40-22", r"NRPO + KL ($\beta{=}0.1$)", C["nrpo"]),
        ("results/m2grpo/2026-05-22_15-36-06", r"M$^2$GRPO", C["m2grpo"]),
        ("results/mappo/2026-05-22_15-36-06-mappo", "MAPPO (50k steps)", C["mappo"]),
    ]
    for run_dir, label, col in runs:
        st, m, sd = seed_mean(run_dir, "eval/formation_error")
        if st is None:
            print(f"  WARN missing {run_dir}")
            continue
        ax.plot(st, m, color=col, lw=1.8, label=label)
        ax.fill_between(st, m - sd, m + sd, color=col, alpha=0.15)
    ax.set_xlabel("Training episode")
    ax.set_ylabel("Eval formation error (m)")
    ax.set_title(r"Formation error vs training ($N=5$, mean $\pm$ std, 3 seeds)")
    ax.legend(loc="lower left", frameon=False)
    ax.set_ylim(bottom=0)

    # inset: KL ablation (mean over seeds)
    axin = ax.inset_axes([0.50, 0.46, 0.46, 0.40])
    kl_runs = [
        ("results/nrpo/2026-05-22_11-31-02", r"$\beta{=}0$", C["kl0"]),
        ("results/nrpo/2026-05-26_17-30-07", r"$\beta{=}.01$", C["kl01"]),
        ("results/nrpo/2026-05-27_17-40-22", r"$\beta{=}.1$", C["kl1"]),
    ]
    for run_dir, label, col in kl_runs:
        st, m, sd = seed_mean(run_dir, "eval/formation_error")
        if st is None:
            continue
        axin.plot(st, m, color=col, lw=1.3, label=label)
    axin.set_title("KL ablation", fontsize=7)
    axin.tick_params(labelsize=6)
    axin.legend(loc="upper right", frameon=False, fontsize=6, handlelength=1.0,
                borderpad=0.2, labelspacing=0.2)
    axin.set_ylim(bottom=0)

    fig.tight_layout(pad=0.4)
    for out in (OUT_EN, OUT_KO):
        fig.savefig(f"{out}/fig_curves.pdf", dpi=150)
    plt.close(fig)
    print("[fig_curves] done.")


# ──────────────────────────────────────────────────────────────────────────────
# Figure 3 — Neighborhood-size scan
# ──────────────────────────────────────────────────────────────────────────────
def fig_nsize():
    print("[fig_nsize] building ...")
    N = np.array([3, 5, 7])
    best_mean = np.array([60.1, 72.2, 66.6])
    best_min = np.array([46.8, 63.8, 58.9])
    final_mean = np.array([50.3, 61.6, 38.8])
    npass = ["2/3", "3/3", "3/3"]

    fig, (axa, axb) = plt.subplots(1, 2, figsize=(6.8, 2.6))

    # (a) best reduction (mean + min marker) vs N
    axa.plot(N, best_mean, "-o", color=C["nrpo"], lw=1.8, ms=6, label="mean best")
    axa.plot(N, best_min, "--s", color="#6baed6", lw=1.4, ms=5, label="min seed")
    axa.axhline(50, color=C["m2grpo"], ls=":", lw=1.3, label="50% pass threshold")
    for x, y, p in zip(N, best_mean, npass):
        axa.annotate(p, (x, y), textcoords="offset points", xytext=(0, 7),
                     ha="center", fontsize=8, fontweight="bold")
    axa.axvspan(4, 8, color="#e8f5e9", zorder=0)  # 3/3 region
    axa.text(6, 78.5, r"robust 3/3 ($N\geq5$)", fontsize=7, ha="center",
             color="#2e7d32")
    axa.set_xticks(N)
    axa.set_xlim(2.6, 7.6)
    axa.set_xlabel("Neighborhood size $N$")
    axa.set_ylabel("Best-eval reduction (%)")
    axa.set_title("(a) Pass-robustness vs $N$")
    axa.set_ylim(40, 84)
    axa.legend(loc="lower center", frameon=False, ncol=1)

    # (b) best vs final (drift gap) vs N
    w = 0.34
    x = np.arange(len(N))
    axb.bar(x - w / 2, best_mean, w, color=C["nrpo"], label="mean best")
    axb.bar(x + w / 2, final_mean, w, color="#9ecae1", label="mean final")
    for i in range(len(N)):
        gap = best_mean[i] - final_mean[i]
        axb.annotate(f"gap {gap:.0f}", (x[i] - w / 2, best_mean[i]),
                     textcoords="offset points", xytext=(0, 3), ha="center",
                     fontsize=7, color="#b30000")
    axb.set_xticks(x)
    axb.set_xticklabels([f"N={n}" for n in N])
    axb.set_ylabel("Reduction (%)")
    axb.set_title("(b) Best-to-final drift grows with $N$")
    axb.set_ylim(0, 95)
    axb.legend(loc="upper center", frameon=False, ncol=2,
               columnspacing=1.0, handlelength=1.3)

    fig.tight_layout(pad=0.5)
    for out in (OUT_EN, OUT_KO):
        fig.savefig(f"{out}/fig_nsize.pdf", dpi=150)
    plt.close(fig)
    print("[fig_nsize] done.")


if __name__ == "__main__":
    fig_signal_degradation()
    fig_learning_curves()
    fig_nsize()
    print("ALL FIGURES WRITTEN to", OUT_EN, "and", OUT_KO)
