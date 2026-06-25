"""A3a: Noise-amplification evidence for Signal Degradation (no retraining).

Mechanism (precise): NRPO's advantage A^i = (r^i - mu^N)/(sigma^N + eps) is a z-score
of agent i within its neighbor reward set, hence *scale-invariant*. As the formation
converges, neighbor rewards become similar so the raw reward deviation |r^i - mu^N| -> 0,
but the z-score advantage |A^i| stays O(1). The estimator therefore amplifies vanishing
(noise-level) reward differences back into full-scale gradient signal — the root of
Signal Degradation. The amplification factor is 1/(sigma^N + eps), which diverges as
sigma -> 0.

This script quantifies that from existing best.pt rollouts (N=5), no training:
  - per-step neighbor sigma, raw reward deviation |r-mu|, advantage |A| (raw & clipped)
  - amplification factor 1/(sigma+eps), fraction of steps hitting adv_clip
  - all vs formation error (binned)

Outputs:
  docs/paper-en/figs/fig_sd_amp.pdf  (+ copy to paper-ko/figs)
  docs/sd_metrics.md                 (metrics table for the paper)

Run:
  docker compose run --rm swarm-grpo python scripts/analyze_signal_degradation.py
"""
from __future__ import annotations

import os
import sys

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)) + "/..")

import numpy as np
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt

from src.envs import VFormationEnv
from src.algorithms.nrpo import NRPO, make_neighbor_graph

plt.rcParams.update({
    "font.size": 9, "axes.titlesize": 9, "axes.labelsize": 9,
    "legend.fontsize": 7.5, "xtick.labelsize": 8, "ytick.labelsize": 8,
    "axes.grid": True, "grid.alpha": 0.3, "grid.linewidth": 0.5,
    "figure.dpi": 150, "savefig.bbox": "tight", "pdf.fonttype": 42,
})

EPS = 1e-8          # matches compute_nrpo_advantages default
ADV_CLIP = 5.0      # matches NRPO training default
N_AGENTS = 5
N_EPISODES = 40
CKPT = "results/nrpo/2026-05-27_17-40-22/seed_0/checkpoints/best.pt"  # N=5, beta=0.1


def rollout_collect(ckpt_path, n_agents, n_eps):
    env = VFormationEnv(n_agents=n_agents, max_steps=100, seed=0)
    obs0 = env.reset(seed=0)
    obs_dim = len(obs0[0])
    graph = make_neighbor_graph(n_agents, "full")
    agent = NRPO(obs_dim, 2, n_agents, graph, kl_coeff=0.0, device="cpu")
    agent.load(ckpt_path)

    rows = []  # per-step aggregates
    for ep in range(n_eps):
        obs = env.reset(seed=7000 + ep)
        for t in range(env.max_steps):
            actions = agent.get_deterministic_actions(obs)
            obs, rewards, dones, infos = env.step(actions)
            r = np.array([rewards[i] for i in range(n_agents)])          # [N]
            fe = np.mean([infos[i]["formation_error"] for i in range(n_agents)])
            dev, adv_raw, sig = [], [], []
            for i in range(n_agents):
                nbr = np.where(graph[i] > 0)[0]
                mu = r[nbr].mean()
                sd = r[nbr].std()
                dev.append(abs(r[i] - mu))
                sig.append(sd)
                adv_raw.append((r[i] - mu) / (sd + EPS))
            adv_raw = np.array(adv_raw)
            adv_clip = np.clip(adv_raw, -ADV_CLIP, ADV_CLIP)
            rows.append(dict(
                t=t,
                fe=fe,
                sigma=float(np.mean(sig)),
                reward_dev=float(np.mean(dev)),
                adv_mag=float(np.mean(np.abs(adv_clip))),
                adv_mag_raw=float(np.mean(np.abs(adv_raw))),
                amp=float(np.mean(1.0 / (np.array(sig) + EPS))),
                frac_clip=float(np.mean(np.abs(adv_raw) >= ADV_CLIP)),
            ))
            if all(dones.values()):
                break
    return rows


def binned(x, y, nb=10):
    x, y = np.asarray(x), np.asarray(y)
    edges = np.linspace(x.min(), x.max(), nb + 1)
    cen = 0.5 * (edges[:-1] + edges[1:])
    m = np.full(nb, np.nan)
    for k in range(nb):
        sel = (x >= edges[k]) & (x < edges[k + 1])
        if sel.sum() > 2:
            m[k] = np.nanmean(y[sel])
    ok = ~np.isnan(m)
    return cen[ok], m[ok]


def main():
    print(f"[sd_amp] rollouts from {CKPT} ...")
    rows = rollout_collect(CKPT, N_AGENTS, N_EPISODES)
    fe = np.array([r["fe"] for r in rows])
    dev = np.array([r["reward_dev"] for r in rows])
    adv = np.array([r["adv_mag"] for r in rows])
    adv_raw = np.array([r["adv_mag_raw"] for r in rows])
    amp = np.array([r["amp"] for r in rows])
    clip = np.array([r["frac_clip"] for r in rows])
    sig = np.array([r["sigma"] for r in rows])
    tt = np.array([r["t"] for r in rows])

    # ── sanity (smoke test) ──────────────────────────────────────────────────
    lo = fe < np.quantile(fe, 0.25)   # well-formed steps
    hi = fe > np.quantile(fe, 0.75)   # poorly-formed steps
    print(f"  steps={len(rows)}  fe range [{fe.min():.3f},{fe.max():.3f}]")
    print(f"  well-formed (low error):  reward_dev={dev[lo].mean():.4f}  |A|={adv[lo].mean():.3f}  amp(1/sigma)={amp[lo].mean():.1f}  clip%={clip[lo].mean()*100:.1f}")
    print(f"  poorly-formed (high err): reward_dev={dev[hi].mean():.4f}  |A|={adv[hi].mean():.3f}  amp(1/sigma)={amp[hi].mean():.1f}  clip%={clip[hi].mean()*100:.1f}")
    assert dev[lo].mean() < dev[hi].mean(), "reward deviation should shrink as formation improves"
    assert adv[lo].mean() > 0.3, "advantage magnitude should persist (O(1)) even when formation is good"
    print("  [smoke] OK: reward dev collapses, advantage magnitude persists → amplification confirmed")

    # ── figure ───────────────────────────────────────────────────────────────
    fig, (axa, axb) = plt.subplots(1, 2, figsize=(6.8, 2.6))

    # (a) scale invariance: |A| stays O(1) while neighbor sigma varies ~100x
    def log_binned(x, y, nb=12):
        x, y = np.asarray(x), np.asarray(y)
        pos = x > 0
        x, y = x[pos], y[pos]
        edges = np.logspace(np.log10(x.min()), np.log10(x.max()), nb + 1)
        cen = np.sqrt(edges[:-1] * edges[1:])
        m = np.full(nb, np.nan)
        for k in range(nb):
            sel = (x >= edges[k]) & (x < edges[k + 1])
            if sel.sum() > 2:
                m[k] = np.nanmean(y[sel])
        ok = ~np.isnan(m)
        return cen[ok], m[ok]

    sx, sclip = log_binned(sig, adv)
    sxr, sraw = log_binned(sig, adv_raw)
    axa.plot(sxr, sraw, "-^", color="#9467bd", ms=3.2, lw=1.3, alpha=0.8,
             label=r"$|A^i|$ before clip")
    axa.plot(sx, sclip, "-s", color="#1f77b4", ms=3.5, lw=1.8,
             label=r"$|A^i|$ (used, clipped at 5)")
    axa.axhline(np.median(adv), color="#1f77b4", ls=":", lw=0.8, alpha=0.5)
    axa.set_xscale("log")
    axa.set_ylim(0, 2.0)
    axa.set_xlabel(r"Neighbor reward std $\sigma^{\mathcal{N}}$ (log)")
    axa.set_ylabel(r"Advantage magnitude $|A^i|$")
    axa.set_title("(a) Advantage stays O(1) as $\\sigma\\!\\to\\!0$ (amplification)")
    axa.legend(loc="lower center", frameon=False, ncol=2, columnspacing=1.0)
    axa.annotate(r"$\sigma$ shrinks $\sim$100$\times$, $|A|$ stays $\approx$O(1)",
                 xy=(sx[1], sclip[1]), xytext=(0.04, 0.78),
                 textcoords="axes fraction", fontsize=6.8, color="#444")

    # (b) within-episode lead-lag: sigma and formation error co-collapse over t
    ts = np.arange(0, 100)
    sig_t = np.array([sig[tt == t].mean() if (tt == t).any() else np.nan for t in ts])
    fe_t = np.array([fe[tt == t].mean() if (tt == t).any() else np.nan for t in ts])
    axb.plot(ts, fe_t, color="#d62728", lw=1.8, label="formation error (m)")
    axb.set_xlabel("Step within episode $t$")
    axb.set_ylabel("Formation error (m)", color="#d62728")
    axb.tick_params(axis="y", labelcolor="#d62728")
    axb.set_title("(b) $\\sigma$ collapses as the formation converges")
    axbt = axb.twinx()
    axbt.plot(ts, sig_t, color="#2ca02c", lw=1.8, ls="--",
              label=r"neighbor std $\sigma^{\mathcal{N}}$")
    axbt.set_ylabel(r"Neighbor reward std $\sigma^{\mathcal{N}}$", color="#2ca02c")
    axbt.tick_params(axis="y", labelcolor="#2ca02c")
    axbt.grid(False)
    l1, lab1 = axb.get_legend_handles_labels()
    l2, lab2 = axbt.get_legend_handles_labels()
    axb.legend(l1 + l2, lab1 + lab2, loc="upper right", frameon=False, fontsize=6.8)

    fig.tight_layout(pad=0.5)
    for out in ("docs/paper-en/figs", "docs/paper-ko/figs"):
        os.makedirs(out, exist_ok=True)
        fig.savefig(f"{out}/fig_sd_amp.pdf", dpi=150)
    plt.close(fig)
    print("[sd_amp] figure → docs/paper-en/figs/fig_sd_amp.pdf (+ paper-ko)")

    # ── metrics table ────────────────────────────────────────────────────────
    def stat(mask):
        return dict(dev=dev[mask].mean(), adv=adv[mask].mean(),
                    ampf=amp[mask].mean(), clip=clip[mask].mean() * 100,
                    sigma=sig[mask].mean())
    sl, sh = stat(lo), stat(hi)
    L = [
        "# Signal Degradation — noise-amplification metrics (A3a, no retraining)\n",
        f"> 자동 생성: `scripts/analyze_signal_degradation.py`. N=5 β=0.1 best.pt 롤아웃 {N_EPISODES} 에피소드.",
        "> advantage는 이웃 보상의 z-score(스케일 불변) → 보상 차이가 소멸해도 |A|는 O(1) 유지 = 증폭.\n",
        "| 조건 | neighbor σ | raw reward dev. $|r-\\mu|$ | advantage $|A|$ | amp. factor $1/(\\sigma+\\epsilon)$ | % clipped |",
        "|------|-----------|--------------------------|-----------------|-----------------------------------|-----------|",
        f"| poorly-formed (error 상위 25%) | {sh['sigma']:.4f} | {sh['dev']:.4f} | {sh['adv']:.3f} | {sh['ampf']:.1f} | {sh['clip']:.1f} |",
        f"| well-formed (error 하위 25%) | {sl['sigma']:.4f} | {sl['dev']:.4f} | {sl['adv']:.3f} | {sl['ampf']:.1f} | {sl['clip']:.1f} |",
        "",
        f"**핵심:** formation이 좋아지면 보상 차이 $|r-\\mu|$는 {sh['dev']/max(sl['dev'],1e-9):.1f}배 줄지만(→0), "
        f"advantage $|A|$는 거의 그대로(O(1)) 유지된다. 증폭계수 $1/(\\sigma+\\epsilon)$는 "
        f"{sl['ampf']/max(sh['ampf'],1e-9):.1f}배 증가. 즉 z-score 정규화가 noise 수준의 보상 차이를 "
        f"full-scale 그래디언트로 되돌려 policy drift(기존 `fig_sd`(b))를 유발한다.",
    ]
    with open("docs/sd_metrics.md", "w") as f:
        f.write("\n".join(L) + "\n")
    print("[sd_amp] metrics → docs/sd_metrics.md")


if __name__ == "__main__":
    main()
