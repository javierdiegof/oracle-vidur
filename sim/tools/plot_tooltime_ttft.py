#!/usr/bin/env python3
"""Figures for the tool-call-length vs TTFT study (stable 48GB regime).

Reads results/tooltime_ttft_sweep.json and writes to results/plots/:
  tooltime_fig1_stall_vs_len.png  -- reload stall vs tool-call length (oracle's lever)
  tooltime_fig2_ttft_composition.png -- TTFT = wait + stall, showing stall is ~1%
  tooltime_fig3_oracle_gap.png    -- oracle-LRU gap on TTFT and stall, per rate
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

ROOT = Path(__file__).resolve().parents[2]
PAIRS = [("Full-Conv Oracle", "Baseline Full LRU"),
         ("Paged Oracle (JIT)", "Naive Paged LRU")]
COLORS = {"Full-Conv Oracle": "#2563eb", "Baseline Full LRU": "#93c4f5",
          "Paged Oracle (JIT)": "#dc2626", "Naive Paged LRU": "#f6a9a0"}


def load(path):
    d = json.loads(Path(path).read_text())
    turn = {k: np.asarray(v, float) for k, v in d["turn_rows"].items()}  # cols: len,ttft,wait,stall
    return d["meta"], d["system"], d["correlations"], turn


def _binned(x, y, bins):
    idx = np.digitize(x, bins)
    cx, cy = [], []
    for b in range(1, len(bins)):
        m = idx == b
        if m.sum() >= 5:
            cx.append(np.median(x[m])); cy.append(np.median(y[m]))
    return np.asarray(cx), np.asarray(cy)


def fig1_stall_vs_len(meta, turn, out):
    rates = meta["rates"]
    fig, axes = plt.subplots(1, len(rates), figsize=(5.2 * len(rates), 4.2), squeeze=False)
    bins = np.logspace(np.log10(0.01), np.log10(1800), 16)
    for ax, rate in zip(axes[0], rates):
        for policy in COLORS:
            key = f"{policy}|{rate}"
            if key not in turn or len(turn[key]) == 0:
                continue
            a = turn[key]
            cx, cy = _binned(a[:, 0], a[:, 3] * 1e3, bins)  # stall ms vs len
            if len(cx):
                ax.plot(cx, cy, "o-", color=COLORS[policy], label=policy, ms=4, lw=1.6)
        ax.set_xscale("log")
        ax.set_xlabel("tool-call length (s, log)")
        ax.set_ylabel("median reload stall (ms)")
        ax.set_title(f"Reload stall vs tool length  (rate={rate})")
        ax.grid(True, alpha=0.3)
        ax.legend(fontsize=8)
    fig.suptitle("The oracle's lever: longer calls → more slack → smaller reload stall", fontsize=11)
    fig.tight_layout()
    fig.savefig(out, dpi=130)
    plt.close(fig)


def fig2_composition(meta, system, out):
    rates = meta["rates"]
    policies = meta["policies"]
    fig, axes = plt.subplots(1, len(rates), figsize=(5.4 * len(rates), 4.2), squeeze=False)
    for ax, rate in zip(axes[0], rates):
        rows = [r for r in system if r["rate"] == rate]
        xs = np.arange(len(policies))
        waits = [np.median([r["mean_wait"] for r in rows if r["policy"] == p]) for p in policies]
        stalls = [np.median([r["mean_stall"] for r in rows if r["policy"] == p]) for p in policies]
        ax.bar(xs, waits, color="#cbd5e1", label="re-admission wait")
        ax.bar(xs, stalls, bottom=waits, color="#dc2626", label="reload stall")
        for i, (w, s) in enumerate(zip(waits, stalls)):
            ax.text(i, w + s, f"stall={s*1e3:.0f}ms\n({100*s/(w+s):.1f}%)",
                    ha="center", va="bottom", fontsize=7)
        ax.set_xticks(xs)
        ax.set_xticklabels([p.replace(" ", "\n") for p in policies], fontsize=7)
        ax.set_ylabel("mean inter-turn TTFT (s)")
        ax.set_title(f"TTFT composition  (rate={rate})")
        ax.legend(fontsize=8)
        ax.grid(True, axis="y", alpha=0.3)
    fig.suptitle("Inter-turn TTFT is ~99% FIFO re-admission wait; the oracle only moves the reload stall",
                 fontsize=11)
    fig.tight_layout()
    fig.savefig(out, dpi=130)
    plt.close(fig)


def fig3_gap(meta, system, out):
    rates = meta["rates"]
    fig, axes = plt.subplots(1, 2, figsize=(11, 4.2))
    width = 0.35
    for ax, (metric, scale, unit, title) in zip(
            axes, [("mean_stall", 1e3, "ms", "reload stall"),
                   ("ttft_mean", 1.0, "s", "total TTFT")]):
        xs = np.arange(len(PAIRS))
        for j, rate in enumerate(rates):
            gaps = []
            for oracle, lru in PAIRS:
                o = np.median([r[metric] for r in system if r["policy"] == oracle and r["rate"] == rate])
                l = np.median([r[metric] for r in system if r["policy"] == lru and r["rate"] == rate])
                gaps.append(scale * (o - l))
            ax.bar(xs + (j - 0.5) * width, gaps, width, label=f"rate={rate}")
        ax.axhline(0, color="k", lw=0.8)
        ax.set_xticks(xs)
        ax.set_xticklabels([f"{o}\nvs {l}" for o, l in PAIRS], fontsize=7)
        ax.set_ylabel(f"oracle − LRU  ({unit}); negative = oracle better")
        ax.set_title(f"Oracle advantage on {title}")
        ax.legend(fontsize=8)
        ax.grid(True, axis="y", alpha=0.3)
    fig.suptitle("Oracle cuts reload stall but barely moves total TTFT (wait-dominated)", fontsize=11)
    fig.tight_layout()
    fig.savefig(out, dpi=130)
    plt.close(fig)


def main():
    path = sys.argv[1] if len(sys.argv) > 1 else str(ROOT / "results/tooltime_ttft_sweep.json")
    meta, system, corr, turn = load(path)
    tag = Path(path).stem.replace("tooltime_ttft_", "")  # e.g. "48gb"
    outdir = ROOT / "results/plots"
    outdir.mkdir(parents=True, exist_ok=True)
    fig1_stall_vs_len(meta, turn, outdir / f"tooltime_{tag}_fig1_stall_vs_len.png")
    fig2_composition(meta, system, outdir / f"tooltime_{tag}_fig2_ttft_composition.png")
    fig3_gap(meta, system, outdir / f"tooltime_{tag}_fig3_oracle_gap.png")
    print(f"Wrote 3 figures ({tag}) to", outdir)
    print("\nSpearman(tool-len, stall) and (tool-len, wait) per policy x rate:")
    for c in corr:
        print(f"  {c['policy']:<18} rate={c['rate']} n={c['n_turns']:<5} "
              f"stall rho={c['spearman_stall']:+.3f}  wait rho={c['spearman_wait']:+.3f}")


if __name__ == "__main__":
    main()
