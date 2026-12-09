#!/usr/bin/env python3
"""Generate crisp poster-proportioned vector SVG figures and assets."""

import json
import os
import statistics as st
import numpy as np
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt

OUT_DIR = "poster/assets"
os.makedirs(OUT_DIR, exist_ok=True)

plt.rcParams.update(
    {
        "svg.fonttype": "none",  # keep crisp selectable vector text in SVG/PDF
        "font.family": "sans-serif",
        "font.sans-serif": ["Arial", "Helvetica Neue", "Helvetica", "DejaVu Sans"],
        "font.size": 9.0,
        "axes.titlesize": 9.8,
        "axes.titleweight": "bold",
        "axes.labelsize": 8.8,
        "xtick.labelsize": 8.2,
        "ytick.labelsize": 8.2,
        "axes.spines.top": False,
        "axes.spines.right": False,
        "axes.edgecolor": "#4a5568",
        "axes.linewidth": 0.8,
        "text.color": "#1a202c",
        "axes.labelcolor": "#1a202c",
        "xtick.color": "#2d3748",
        "ytick.color": "#2d3748",
    }
)

raw_ss = json.load(open("results/steady_state_n200_cache.json"))
OUT_SS = {pk: {float(l): v for l, v in by_l.items()} for pk, by_l in raw_ss.items()}
ADM_DATA = json.load(open("results/admission_n200_cache.json"))

LAMBDAS = [0.008, 0.010, 0.012, 0.014, 0.015, 0.018, 0.020]


def save_svg(fig, name):
    p = os.path.join(OUT_DIR, f"{name}.svg")
    fig.savefig(p, format="svg", bbox_inches="tight", transparent=True)
    plt.close(fig)
    print(f"Wrote {p}")


# ---------------------------------------------------------------------------
# 1. Finding 1: Drop & Recompute vs. CPU Offload (1x2 horizontal)
# ---------------------------------------------------------------------------
POL_F1 = [
    ("drop", "Drop & Recompute", "#FF5F05"),
    ("anti", "Anti-oracle", "#9ecae1"),
    ("lru", "LRU", "#4292c6"),
    ("bel", "Belady oracle", "#2171b5"),
    ("free", "Free transfers", "#13294B"),
]

fig, axs = plt.subplots(1, 2, figsize=(5.05, 2.38))
x = np.arange(len(LAMBDAS))
w = 0.155
for ax, (k, title) in zip(
    axs, [("ttft_p99", "p99 Inter-Turn TTFT (s, log)"), ("mean_e2e_s", "Mean E2E Latency (s)")]
):
    top = 0.0
    is_log = (k == "ttft_p99")
    for j, (p, lab, c) in enumerate(POL_F1):
        vals = [OUT_SS[p][l][k] for l in LAMBDAS]
        top = max(top, max(vals))
        ax.bar(x + (j - 2.0) * w, vals, w * 0.92, color=c, label=lab if ax is axs[0] else None, zorder=3)
        if p == "drop":
            for i, (xi, vi) in enumerate(zip(x + (j - 2.0) * w, vals)):
                if is_log:
                    if i == 0:
                        continue
                    lbl_v = f"{vi:,.0f}" if vi >= 10 else f"{vi:.1f}"
                    ax.text(xi, vi * 1.15, lbl_v, ha="center", va="bottom", fontsize=6.4, fontweight="bold", color="#c2410c")
                else:
                    if i < 2:
                        continue
                    x_lbl = xi - (0.06 if i == 2 else 0.0)
                    y_lbl = vi + top * (0.045 if i == 2 else 0.016)
                    ax.text(x_lbl, y_lbl, f"{vi:,.0f}", ha="center", va="bottom", fontsize=6.4, fontweight="bold", color="#c2410c")
    for i, l in enumerate(LAMBDAS):
        vv = [OUT_SS[p][l][k] for p, *_ in POL_F1[1:]]
        lbl = f"{st.mean(vv):.1f}" if max(vv) < 10 else f"{st.mean(vv):,.0f}"
        if not is_log and i == 0:
            continue
        if is_log:
            x_blue = x[i] if i == 0 else x[i] + 0.60 * w
            y_blue = max(vv) * 1.15
        else:
            x_blue = x[i] + (1.05 * w if i == 2 else 0.65 * w)
            y_blue = max(vv) + top * 0.016
        ax.text(x_blue, y_blue, lbl, ha="center", va="bottom", fontsize=6.4, color="#13294B")
    if not is_log:
        ax.text(x[0], OUT_SS["drop"][LAMBDAS[0]][k] + top * 0.016, f"{OUT_SS['drop'][LAMBDAS[0]][k]:,.0f}", ha="center", va="bottom", fontsize=6.4, color="#13294B")
    # Highlight 44x / 7.9x at lam = 0.015 without crossing the lam = 0.014 bar label
    idx15 = LAMBDAS.index(0.015)
    drop_v = OUT_SS["drop"][0.015][k]
    mult = "44×" if is_log else "7.9×"
    if is_log:
        ax.annotate(
            f"{mult} worse\n(λ=0.015)",
            xy=(idx15 - 2.0 * w - 0.07, 255),
            xytext=(0.95, 620),
            fontsize=7.0,
            fontweight="bold",
            color="#c2410c",
            ha="center",
            arrowprops=dict(arrowstyle="->", color="#FF5F05", lw=0.95, shrinkA=0, shrinkB=2, connectionstyle="arc3,rad=-0.24"),
            zorder=5,
        )
        ax.set_yscale("log")
        ax.set_ylim(0.15, 2400)
        ax.set_yticks([0.3, 1, 3, 10, 30, 100, 300])
        ax.set_yticklabels(["0.3", "1", "3", "10", "30", "100", "300"])
        ax.minorticks_off()
    else:
        ax.annotate(
            f"{mult} worse\n(λ=0.015)",
            xy=(idx15 - 2.0 * w - 0.07, drop_v * 0.90),
            xytext=(1.15, top * 0.88),
            fontsize=7.1,
            fontweight="bold",
            color="#c2410c",
            ha="center",
            arrowprops=dict(arrowstyle="->", color="#FF5F05", lw=0.95, shrinkA=0, shrinkB=2, connectionstyle="arc3,rad=-0.20"),
            zorder=5,
        )
        ax.set_ylim(0, top * 1.22)
    ax.set_title(title, pad=4)
    ax.set_xticks(x)
    ax.set_xticklabels([f"{l:.3f}"[1:] for l in LAMBDAS], fontsize=7.0)
    ax.set_xlabel("Arrival rate λ (conv/s)")
    ax.grid(axis="y", alpha=0.25, zorder=0)
    ax.set_axisbelow(True)

h_, l_ = axs[0].get_legend_handles_labels()
fig.legend(h_, l_, loc="upper center", ncol=5, frameon=False, fontsize=7.6, handlelength=0.9, columnspacing=0.8, bbox_to_anchor=(0.5, 1.03))
fig.tight_layout(rect=(0, 0, 1, 0.89))
save_svg(fig, "fig1_poster")


# ---------------------------------------------------------------------------
# 2. Finding 2a: Steady-state queue & 9-policy invariance (1x2 horizontal)
# ---------------------------------------------------------------------------
POL_9 = [
    "anti", "lru", "bel", "free", "small", "large", "rand", "full_lru", "full_large"
]
fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(5.05, 2.38))
cmap = plt.cm.viridis(np.linspace(0.08, 0.88, len(LAMBDAS)))
for lam, c in zip(LAMBDAS, cmap):
    r = OUT_SS["lru"][lam]
    la = r["last_arrival"]
    pts = [(t / 3600.0, w) for t, w, _, _, _ in r["ts"]]
    ax1.plot([p[0] for p in pts], [p[1] for p in pts], label=f"{lam:.3f}", color=c, lw=1.3)
    la_pt = min(pts, key=lambda p: abs(p[0] - la / 3600.0))
    ax1.scatter([la_pt[0]], [la_pt[1]], color=c, s=18, zorder=5, edgecolor="black", linewidth=0.5)
ax1.set_title("(a) Admission Queue WAITING(t)", pad=4)
ax1.set_xlabel("Time (h)")
ax1.set_ylabel("Queued convs")
ax1.legend(title="λ (/s)", fontsize=7.2, title_fontsize=7.5, frameon=False, loc="upper right", handlelength=1.1, labelspacing=0.2)
ax1.grid(axis="y", alpha=0.25)

all_ys = []
for pkey in POL_9:
    ys = [OUT_SS[pkey][l]["ttft_p99"] for l in LAMBDAS]
    all_ys.append(ys)
    ax2.plot(LAMBDAS, ys, "-", color="#3b82f6", lw=1.1, alpha=0.55)
mean_ys = np.mean(all_ys, axis=0)
ax2.plot(LAMBDAS, mean_ys, "o-", color="#13294B", lw=1.5, markersize=3.8, zorder=5, label="All 9 eviction configs")
ax2.axvline(0.0165, color="#FF5F05", ls="--", lw=1.1)
ax2.text(0.0169, 2.5, "λ* ≈ 0.017\n(saturation)", fontsize=7.2, fontweight="bold", color="#c2410c", va="bottom")
ax2.set_title("(b) 9-Policy Latency Invariance", pad=4)
ax2.set_xlabel("Arrival rate λ (conv/s)")
ax2.set_ylabel("p99 TTFT (s)")
ax2.set_xticks([0.008, 0.012, 0.016, 0.020])
ax2.set_xticklabels(["0.008", "0.012", "0.016", "0.020"])
ax2.legend(fontsize=7.4, frameon=False, loc="upper left")
ax2.grid(axis="y", alpha=0.25)
fig.tight_layout()
save_svg(fig, "fig2_poster")


# ---------------------------------------------------------------------------
# 3. Finding 2b: Runtime breakdown (Single crisp chart + stall callout)
# ---------------------------------------------------------------------------
TIME_PARTS = [
    ("DECODE", "Decode (GPU)", "#2563eb"),
    ("TOOL", "Tool call (off-GPU)", "#cbd5e1"),
    ("WAITING", "Waiting for admission", "#FF5F05"),
    ("STALL", "KV reload stall", "#b91c1c"),
]
fig, ax = plt.subplots(figsize=(5.05, 2.38))
x = np.arange(len(LAMBDAS))
bot_abs = np.zeros(len(LAMBDAS))
totals = np.array([sum(OUT_SS["lru"][l]["state_seconds"].values()) / OUT_SS["lru"][l]["total_requests"] for l in LAMBDAS])
for k, lab, c in TIME_PARTS:
    vals = np.array([OUT_SS["lru"][l]["state_seconds"].get(k, 0.0) / OUT_SS["lru"][l]["total_requests"] for l in LAMBDAS])
    ax.bar(x, vals, bottom=bot_abs, width=0.46, color=c, edgecolor="white", lw=0.6, label=lab, zorder=3)
    bot_abs += vals
for xi, tot, l in zip(x, totals, LAMBDAS):
    stl = OUT_SS["lru"][l]["state_seconds"]["STALL"] / OUT_SS["lru"][l]["total_requests"]
    ax.text(xi, tot + max(totals) * 0.025, f"stall:\n{100*stl/tot:.2f}%", ha="center", va="bottom", fontsize=7.0, fontweight="bold", color="#b91c1c")
ax.set_xlim(-0.55, len(LAMBDAS) - 0.45)
ax.set_xticks(x)
ax.set_xticklabels([f"{l:.3f}" for l in LAMBDAS], fontsize=7.4)
ax.set_xlabel("Arrival rate λ (conversations/s)")
ax.set_ylabel("Mean time / conv (s)")
ax.set_ylim(0, max(totals) * 1.24)
ax.legend(loc="upper left", frameon=False, fontsize=7.8, ncol=1)
ax.grid(axis="y", alpha=0.25, zorder=0)
ax.set_axisbelow(True)
fig.tight_layout()
save_svg(fig, "fig3_poster")


# ---------------------------------------------------------------------------
# 4. Finding 3: Admission scheduling trade-offs (1x3 horizontal bars)
# ---------------------------------------------------------------------------
ADM = [
    ("Index order",            "idx",         "#64748b"),
    ("FIFO + LRU",             "lru",         "#3b82f6"),
    ("SRT (oracle)",           "srt",         "#13294B"),
    ("Small + Age (30s)",      "small_age30", "#0d9488"),
    ("Smallest + LRU",         "smallest",    "#FF5F05"),
]
fig, axs = plt.subplots(1, 3, figsize=(5.10, 1.40), sharey=True)
y = np.arange(len(ADM))
for ax, k, title, xlim in [
    (axs[0], "ttft_p99",   "p99 TTFT (s)", 340),
    (axs[1], "ttft_p50",   "p50 TTFT (s)", 125),
    (axs[2], "mean_e2e_s", "Mean E2E (s)", 5400),
]:
    vals = [ADM_DATA[p]["0.03"][k] for _, p, _ in ADM]
    cols = [c for _, _, c in ADM]
    ax.barh(y, [min(v, xlim * 0.85) for v in vals], height=0.62, color=cols, zorder=3)
    for yi, v in zip(y, vals):
        if v > xlim * 0.88:
            ax.text(xlim * 0.81, yi, f"{v:,.0f} →", ha="right", va="center", fontsize=7.4, color="white", fontweight="bold", zorder=4)
        else:
            fmt = f"{v:.1f}" if v < 200 else f"{v:,.0f}"
            ax.text(v + xlim * 0.025, yi, fmt, ha="left", va="center", fontsize=7.4, fontweight="bold" if cols[yi] == "#13294B" else "normal")
    ax.set_xlim(0, xlim)
    ax.set_title(title, pad=4)
    ax.grid(axis="x", alpha=0.25, zorder=0)
    ax.set_axisbelow(True)
axs[0].set_yticks(y)
axs[0].set_yticklabels([lab for lab, _, _ in ADM], fontsize=8.2)
axs[0].invert_yaxis()
fig.tight_layout()
save_svg(fig, "fig4_poster")

# Print exact verification numbers
print("\n--- Verified Numbers Summary ---")
for lam in [0.012, 0.015, 0.020]:
    print(f"SS lam={lam}: drop p99={OUT_SS['drop'][lam]['ttft_p99']:.1f} e2e={OUT_SS['drop'][lam]['mean_e2e_s']:.1f} | "
          f"lru p99={OUT_SS['lru'][lam]['ttft_p99']:.1f} e2e={OUT_SS['lru'][lam]['mean_e2e_s']:.1f} | "
          f"anti evict_gb={OUT_SS['anti'][lam]['total_evicted_gb']:.0f} bel evict_gb={OUT_SS['bel'][lam]['total_evicted_gb']:.0f}")
for lab, p, _ in ADM:
    r = ADM_DATA[p]["0.03"]
    print(f"ADM {lab}: p99={r['ttft_p99']:.1f} p50={r['ttft_p50']:.1f} e2e={r['mean_e2e_s']:.1f}")
