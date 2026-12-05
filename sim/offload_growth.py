#!/usr/bin/env python3
"""Does offloaded (CPU-DRAM) KV grow without bound under a constant load?

Holds lambda constant for a fixed window T (arrivals keep coming the whole
time; the sim stops at T, so there is no drain phase) and samples, every
60 s, the KV currently offloaded to DRAM and the number of sessions in the
system. Uncapped Paged LRU, so overflow goes to DRAM rather than a queue.

    python3 sim/offload_growth.py          # run (~10 min), writes results/offload_growth.json
    python3 sim/offload_growth.py --plot   # results/plots/offload_growth_48gb.png

Also samples the ADMISSION QUEUE (sessions ready but not admitted, state
WAITING). Steady state = that queue has no upward trend. To find the largest
such lambda under the fair scheduler:

    python3 sim/offload_growth.py --policy CoopSchedLRU \\
        --rates 0.010 0.011 0.012 0.013 0.014 --seeds 1 2 3 \\
        --out results/queue_stability.json
"""
from __future__ import annotations

import json
import os
import sys
from concurrent.futures import ProcessPoolExecutor

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from sim.coop_sim import POLICIES, build_workload  # noqa: E402
from sim.scheduler_sim import CostModel, KVGeometry, PCIeLink, St  # noqa: E402

TRACE = "data/external_traces/exgentic_swebench.jsonl"
RATES = [0.010, 0.015, 0.022]
SEEDS = [1, 2]
T, HBM, DT = 12_000.0, 48.0, 60.0
WARMUP = 900.0          # ~p90 uncontended session lifetime; TTFT window = [WARMUP, T]
R_CAP = 300_000
SCHED = dict(r_cap=R_CAP, order="index", urgent_s=1.0, cap_mode="soft",
             backfill=True, reserve="urgent_only")          # Coop's fair scheduler
# every implemented policy, with the config run_coop_experiments.py uses for it
POLICY_KW = {
    "FullLRU": {},
    "PagedLRU": {},
    "PagedOracle": {},
    "CapLRU": {"r_cap": R_CAP},
    "CapOracle": {"r_cap": R_CAP},
    "Coop": dict(SCHED, queue_aware_evict=True, protect_k=4, prefetch_k=4),
    "CoopSchedLRU": SCHED,            # fair sched + paged LRU replacement
    "CoopSchedAnti": SCHED,           # fair sched + adversarial (anti-Belady) replacement
    "CoopSchedDrop": SCHED,           # fair sched + drop evicted KV, re-prefill (no CPU tier)
}


class OffloadSampler:
    """Records (t, offloaded GB, sessions in system, admission queue) every DT s."""

    def __init__(self, *a, **kw):
        super().__init__(*a, **kw)
        self.samples: list[tuple[float, float, int, int]] = []
        self._next_sample = 0.0
        self.turn_ready: list[float] = []        # ready time of each turn_rows entry

    def _on_step_track(self) -> None:
        n0 = len(self.turn_rows)
        super()._on_step_track()
        for r in self.turn_rows[n0:]:            # rows are logged at first decode: ready = now - TTFT
            self.turn_ready.append(self.now - r[0])

    def advance_once(self, horizon: float = float("inf")) -> bool:
        ret = super().advance_once(horizon)
        gb_per_block = self.geom.bytes_per_token * self.geom.block_tokens / 1024 ** 3
        while self.now >= self._next_sample:
            off = sum(e["blocks"] for e in self.offloaded_dram.values()) * gb_per_block
            arrived = [lv for lv in self.live if lv.arrival <= self.now]
            in_sys = sum(1 for lv in arrived if lv.state != St.DONE)
            queue = sum(1 for lv in arrived if lv.state == St.WAITING)
            self.samples.append((self._next_sample, off, in_sys, queue))
            self._next_sample += DT
        return ret


def one(rate: float, seed: int, policy: str = "PagedLRU") -> dict:
    n = int(rate * T) + 20                      # enough arrivals to cover the window
    sampled, arrivals = build_workload(n, seed, rate, TRACE)
    cls = type(f"Sampled{policy}", (OffloadSampler, POLICIES[policy]), {})
    sim = cls(traces=sampled, arrival_times=arrivals, kv_hbm_gb=HBM,
              geom=KVGeometry(layers=32),
              cost=CostModel.from_calibration("results/sim_costmodel_h100_0905b.json"),
              link=PCIeLink.from_calibration("results/sim_calibration.json"),
              **POLICY_KW[policy])
    sim.run(max_time=T)
    t, off, nsys, q = (np.array(c) for c in zip(*sim.samples))
    half = t >= T / 2                            # trend over the 2nd half (past warm-up)
    q2, q4 = (t >= T / 4) & (t < T / 2), t >= 3 * T / 4
    slope = lambda y: float(np.polyfit(t[half], y[half], 1)[0] * 3600.0)
    R = np.array(sim.turn_rows)[:, :3]           # (TTFT, queue wait, reload stall)
    win = R[np.array(sim.turn_ready) >= WARMUP]  # steady-state window [WARMUP, T]
    return dict(rate=rate, seed=seed, policy=policy, t=t.tolist(), off_gb=off.tolist(),
                ttft_win=win[:, 0].round(4).tolist(), queue_win=win[:, 1].round(4).tolist(),
                stall_win=win[:, 2].round(4).tolist(),
                in_sys=nsys.tolist(), queue=q.tolist(),
                evictions=int(getattr(sim, "total_evictions", 0)),
                off_slope_gb_per_hr=slope(off), sys_slope_per_hr=slope(nsys),
                queue_slope_per_hr=slope(q),
                off_mean_q2=float(off[q2].mean()), off_mean_q4=float(off[q4].mean()),
                queue_mean_q2=float(q[q2].mean()), queue_mean_q4=float(q[q4].mean()))


def plot(path: str = "results/offload_growth.json",
         out: str = "results/plots/offload_growth_48gb.png") -> None:
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    rows = json.load(open(path))
    col = {0.010: "#1baf7a", 0.015: "#eda100", 0.022: "#eb6834"}
    fig, (a1, a2) = plt.subplots(1, 2, figsize=(12.5, 4.6))
    for r in rows:
        t = np.array(r["t"]) / 3600
        lab = f"λ = {r['rate']:.3f}" if r["seed"] == SEEDS[0] else None
        ls = "-" if r["seed"] == SEEDS[0] else "--"
        a1.plot(t, r["off_gb"], ls, color=col[r["rate"]], lw=1.6, label=lab)
        a2.plot(t, r["in_sys"], ls, color=col[r["rate"]], lw=1.6, label=lab)
    a1.set(xlabel="time (h), constant arrival rate", ylabel="KV offloaded to DRAM now (GB)",
           title="(a) Offloaded KV: flat at 0.010, levels off at 0.022")
    a2.set(xlabel="time (h), constant arrival rate", ylabel="sessions in system",
           title="(b) What grows without bound is the session backlog")
    for a in (a1, a2):
        a.legend(frameon=False)
    fig.suptitle("Uncapped Paged LRU, SWE-bench, 48 GB HBM  (solid = seed 1, dashed = seed 2)",
                 fontsize=10.5, color="#5b6b7b")
    fig.tight_layout()
    os.makedirs(os.path.dirname(out), exist_ok=True)
    fig.savefig(out, bbox_inches="tight", facecolor="white")
    print("wrote", out)


def main() -> None:
    import argparse
    ap = argparse.ArgumentParser()
    ap.add_argument("--plot", action="store_true")
    ap.add_argument("--policy", nargs="+", default=["PagedLRU"],
                    choices=sorted(POLICY_KW) + ["all"])
    ap.add_argument("--rates", type=float, nargs="+", default=RATES)
    ap.add_argument("--seeds", type=int, nargs="+", default=SEEDS)
    ap.add_argument("--out", default="results/offload_growth.json")
    a = ap.parse_args()
    if a.plot:
        return plot()
    pols = list(POLICY_KW) if "all" in a.policy else a.policy
    jobs = [(r, s, p) for p in pols for r in a.rates for s in a.seeds]
    with ProcessPoolExecutor(max_workers=4) as ex:
        rows = list(ex.map(one, *zip(*jobs)))
    os.makedirs(os.path.dirname(a.out) or ".", exist_ok=True)
    json.dump(rows, open(a.out, "w"))
    print(f"{'policy':>14}{'lambda':>7}{'seed':>5}{'evict':>7}{'off GB q4':>10}"
          f"{'queue q2':>9}{'queue q4':>9}{'queue slope/h':>14}"
          f"{'TTFT p50':>9}{'TTFT p99':>9}{'turns':>7}")
    for r in rows:
        tw = np.array(r["ttft_win"])
        print(f"{r['policy']:>14}{r['rate']:7.3f}{r['seed']:5d}{r['evictions']:7d}"
              f"{r['off_mean_q4']:10.2f}{r['queue_mean_q2']:9.2f}{r['queue_mean_q4']:9.2f}"
              f"{r['queue_slope_per_hr']:14.2f}{np.percentile(tw, 50):9.2f}"
              f"{np.percentile(tw, 99):9.2f}{len(tw):7d}")
    print("\npooled over seeds (TTFT window = turns ready after WARMUP):")
    print(f"{'policy':>14}{'lambda':>7}{'TTFT p50':>9}{'TTFT p99':>9}{'mean queue':>11}"
          f"{'mean stall':>11}{'top1% queue':>12}{'top1% stall':>12}{'queue slope/h':>14}")
    for p in pols:
        for rate in a.rates:
            g = [r for r in rows if r["policy"] == p and r["rate"] == rate]
            tw = np.concatenate([r["ttft_win"] for r in g])
            qw = np.concatenate([r["queue_win"] for r in g])
            sw = np.concatenate([r["stall_win"] for r in g])
            top = tw >= np.percentile(tw, 99)
            print(f"{p:>14}{rate:7.3f}{np.percentile(tw, 50):9.2f}{np.percentile(tw, 99):9.2f}"
                  f"{qw.mean():11.3f}{sw.mean():11.3f}{qw[top].mean():12.2f}{sw[top].mean():12.2f}"
                  f"{np.median([r['queue_slope_per_hr'] for r in g]):14.2f}")


if __name__ == "__main__":
    main()
