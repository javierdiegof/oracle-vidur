#!/usr/bin/env python3
"""Steady-state figures (sim/offload_growth.py outputs).

  1. results/plots/steady_lambda_sweep_48gb.png   <- results/queue_stability.json
     admission queue over time at constant lambda (fair scheduler, 3 seeds)
  2. results/plots/steady_policies_0011_48gb.png  <- results/steady_policies_0011.json
     every implemented policy at lambda = 0.011, TTFT after the 15-min warm-up

    python3 sim/tools/plot_steady_state.py
"""
import json
import os

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402

INK, MUT = "#1b2733", "#5b6b7b"
plt.rcParams.update({"font.size": 11, "axes.edgecolor": MUT, "axes.labelcolor": INK,
                     "text.color": INK, "xtick.color": INK, "ytick.color": MUT, "figure.dpi": 130})


def plot_lambda_sweep(path="results/queue_stability.json",
                      out="results/plots/steady_lambda_sweep_48gb.png"):
    rows = json.load(open(path))
    rates = sorted({r["rate"] for r in rows})
    cols = dict(zip(rates, ["#1baf7a", "#2a78d6", "#eda100", "#eb6834", "#b42318"]))
    fig, ax = plt.subplots(figsize=(10, 5.2))
    for lam in rates:
        g = [r for r in rows if r["rate"] == lam]
        t = np.array(g[0]["t"]) / 3600
        q = np.mean([r["queue"] for r in g], axis=0)
        k = np.ones(15)                                              # 15-min rolling mean,
        q = np.convolve(q, k, mode="same") / np.convolve(np.ones_like(q), k, mode="same")  # no edge droop
        ev = [r["evictions"] for r in g]
        sl = np.median([r["queue_slope_per_hr"] for r in g])
        steady = all(r["queue_mean_q4"] <= 2 * max(r["queue_mean_q2"], 0.2) for r in g)
        lab = (f"λ = {lam:.3f}   {min(ev)/1e3:.1f}–{max(ev)/1e3:.1f}K evictions   "
               f"queue slope {sl:+.1f}/h   {'steady' if steady else 'growing'}")
        ax.plot(t, q, color=cols[lam], lw=2.4 if lam == 0.011 else 1.7, label=lab)
    ax.set_xlabel("time (h), constant arrival rate")
    ax.set_ylabel("admission queue (sessions waiting, mean of 3 seeds)")
    ax.set_xlim(0, t[-1])
    ax.set_ylim(0, None)
    ax.legend(frameon=False, fontsize=9.5, loc="upper left")
    ax.set_title("Steady state = admission queue does not grow:  largest such λ is 0.011\n"
                 "Fair scheduler, SWE-bench, 48 GB, 3.3 h of constant arrivals, seeds 1–3",
                 fontweight="bold", fontsize=11.5)
    _save(fig, out)


POLICIES = [  # (key, label, color, group)
    ("FullLRU", "Uncapped\nFull LRU", "#9a9893", "uncapped scheduler"),
    ("PagedLRU", "Uncapped\nLRU", "#e87ba4", "uncapped scheduler"),
    ("PagedOracle", "Uncapped\nOracle", "#eda100", "uncapped scheduler"),
    ("CoopSchedLRU", "Fair sched\n+ LRU", "#7fb2ea", "fair scheduler"),
    ("Coop", "Coop\n(proposed)", "#2a78d6", "fair scheduler"),
    ("CoopSchedAnti", "Fair sched\n+ anti-oracle", "#8a63d2", "fair scheduler"),
    ("CoopSchedDrop", "Fair sched\n+ drop KV", "#5b6b7b", "fair scheduler"),
    ("CapLRU", "Cap LRU\n300K", "#1baf7a", "hard 300K cap*"),
    ("CapOracle", "Cap Oracle\n300K", "#eb6834", "hard 300K cap*"),
]


def plot_policies(path="results/steady_policies_0011.json",
                  out="results/plots/steady_policies_0011_48gb.png"):
    rows = json.load(open(path))
    pooled = lambda k: np.concatenate([r["ttft_win"] for r in rows if r["policy"] == k])
    p50 = [np.percentile(pooled(k), 50) for k, *_ in POLICIES]
    p99 = [np.percentile(pooled(k), 99) for k, *_ in POLICIES]
    labels = [lab for _, lab, *_ in POLICIES]
    colors = [c for *_, c, _ in POLICIES]
    x = np.arange(len(POLICIES))
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(16, 5.6))

    b1 = ax1.bar(x, p99, 0.66, color=colors, alpha=0.9, edgecolor=INK, linewidth=0.6)
    ax1.bar_label(b1, fmt="%.2f s", fontsize=9, padding=3)
    ax1.set_ylabel("p99 inter-turn TTFT (s)")
    ax1.set_title("(a) p99 TTFT: replacement policy changes nothing;\n"
                  "dropping KV and hard caps do", fontweight="bold")

    w = 0.38
    bm = ax2.bar(x - w / 2, p50, w, color="#c9d6e3", edgecolor=MUT, linewidth=0.5, label="p50")
    bp = ax2.bar(x + w / 2, p99, w, color=colors, edgecolor=INK, linewidth=0.6, label="p99")
    ax2.bar_label(bm, fmt="%.2f", fontsize=7.5, padding=2, color=MUT)
    ax2.bar_label(bp, fmt="%.2f", fontsize=8, padding=2)
    ax2.set_ylabel("inter-turn TTFT (s)")
    ax2.set_title("(b) Median TTFT ≈ 0.35 s for every policy —\nthe differences are all in the tail",
                  fontweight="bold")
    ax2.legend(handles=[bm, plt.Rectangle((0, 0), 1, 1, color=INK)], labels=["p50", "p99"],
               frameon=False, fontsize=10, loc="center left")

    top = max(p99) * 1.28
    for ax in (ax1, ax2):
        ax.set_xticks(x)
        ax.set_xticklabels(labels, fontsize=8.6)
        ax.set_ylim(0, top)
        for edge in (2.5, 6.5):                                      # scheduler group dividers
            ax.axvline(edge, color=MUT, lw=0.8, ls=":")
        for lo, hi, name in ((0, 2, "uncapped scheduler"), (3, 6, "fair scheduler"),
                             (7, 8, "hard 300K cap*")):
            ax.text((lo + hi) / 2, top * 0.95, name, ha="center", va="top", fontsize=9, color=MUT)

    fig.suptitle("All implemented policies at steady state  λ = 0.011  (SWE-bench, 48 GB, 3.3 h constant load, "
                 "seeds 1–3 pooled, TTFT for turns after a 15-min warm-up)\n"
                 "* hard caps are not quite steady at 0.011: their admission queue drifts up ~0.5/h",
                 y=1.03, fontsize=10.5, color=MUT)
    _save(fig, out)


def _save(fig, out):
    fig.tight_layout()
    os.makedirs(os.path.dirname(out), exist_ok=True)
    fig.savefig(out, bbox_inches="tight", facecolor="white")
    print("wrote", out)


if __name__ == "__main__":
    plot_lambda_sweep()
    plot_policies()
