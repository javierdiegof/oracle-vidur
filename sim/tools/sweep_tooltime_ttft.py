#!/usr/bin/env python3
"""Long-horizon tool-call length vs TTFT & throughput (heterogeneous mix).

Motivation: real SWE-bench traces top out at ~5 min/call, and a *uniform*
scale-up makes reload trivial for every policy (slack >> reload RTT), erasing
the oracle's edge. The interesting regime is a HETEROGENEOUS mix -- mostly
short real calls plus a fraction of synthetic long (10-30 min) calls -- where
the oracle's slack-aware victim selection should concentrate the inter-turn
TTFT penalty on long-idle sessions and protect soon-returning ones.

We measure two things against tool-call length:
  * Latency  : per-turn inter-turn TTFT (and its re-admission WAIT component),
               attributed to the length of the call that just returned
               (sim.turn_ttft_rows: runtime_id, tool_len, ttft, wait, stall, prefill).
  * Throughput: completions, makespan, evictions/reloads at the system level,
               as a function of how many long-idle sessions are present (long_frac).

Pairs (oracle vs matched reactive-LRU baseline):
    Paged Oracle (JIT)  <->  Naive Paged LRU
    Full-Conv Oracle    <->  Baseline Full LRU

Usage:
    python3 sim/tools/sweep_tooltime_ttft.py --smoke
    python3 sim/tools/sweep_tooltime_ttft.py
"""
from __future__ import annotations

import argparse
import json
import random
import sys
from concurrent.futures import ProcessPoolExecutor
from dataclasses import replace
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

from sim.scheduler_sim import (  # noqa: E402
    KVGeometry, CostModel, PCIeLink, RequestTrace, poisson_arrivals,
)
from sim.paged_vs_oracle import POLICY_MAP  # noqa: E402
from sim.verify_evictions import load_openhands_traces  # noqa: E402

POLICIES = ["Paged Oracle (JIT)", "Naive Paged LRU",
            "Full-Conv Oracle", "Baseline Full LRU"]
PAIRS = [("Paged Oracle (JIT)", "Naive Paged LRU"),
         ("Full-Conv Oracle", "Baseline Full LRU")]
TRACE_PATH = "data/swebench_traces.jsonl"

LONG_MIN_S = 600.0    # 10 min
LONG_MAX_S = 1800.0   # 30 min


def build_workload(traces, n, seed, long_frac, long_min_s, long_max_s):
    """Sample n sessions; inject one long tool call into a `long_frac` fraction.

    The injected length is drawn uniformly in [long_min_s, long_max_s] per
    session, giving a continuous spread of tool-call lengths to correlate on.
    Returns (sampled_traces, injected_len_by_index) where injected_len is 0.0
    for sessions left short.
    """
    rng = random.Random(seed)
    base = [rng.choice(traces) for _ in range(n)]
    out, injected = [], []
    for tr in base:
        iters = list(tr.iters)
        inj = 0.0
        if iters and rng.random() < long_frac:
            # Inject into a non-final iter so KV is resident across the long idle.
            j = rng.randrange(0, len(iters) - 1) if len(iters) > 1 else 0
            inj = rng.uniform(long_min_s, long_max_s)
            iters[j] = replace(iters[j], tool_time=inj)
        out.append(replace(tr, iters=iters))
        injected.append(inj)
    return out, injected


def run_one(task):
    (pname, long_frac, seed, kv_hbm_gb, rate, n_requests, max_time,
     long_min_s, long_max_s) = task

    traces = load_openhands_traces(TRACE_PATH)
    sampled, _ = build_workload(traces, n_requests, seed, long_frac, long_min_s, long_max_s)
    arrivals = poisson_arrivals(n_requests, rate=rate, seed=seed)

    geom = KVGeometry(layers=32)
    cost = CostModel.from_calibration("results/sim_costmodel_h100_0905b.json")
    link = PCIeLink.from_calibration("results/sim_calibration.json")
    sim = POLICY_MAP[pname](traces=sampled, arrival_times=arrivals, kv_hbm_gb=kv_hbm_gb,
                            geom=geom, cost=cost, link=link)
    sim.run(max_time=max_time)
    s = sim.summary()

    key = {"policy": pname, "long_frac": long_frac, "seed": seed,
           "kv_hbm_gb": kv_hbm_gb, "rate": rate, "n_requests": n_requests}
    system = {
        "done": s["done"], "makespan_done_s": s["makespan_done_s"],
        "mean_e2e_s": s["mean_e2e_s"], "ttft_mean": s["ttft_mean"],
        "ttft_p99": s["ttft_p99"], "mean_wait": s["ttft_decomp"]["mean_wait"],
        "mean_stall": s["ttft_decomp"]["mean_stall"],
        "total_evictions": s["total_evictions"], "total_reloads": s["total_reloads"],
        "tool_returns": s["tool_returns"],
    }
    # Per-turn (tool_len, ttft, wait, stall) rows for the correlation.
    rows = [(tl, tot, w, st_) for (_rid, tl, tot, w, st_, _pf) in sim.turn_ttft_rows]
    return key, system, rows


# ----------------------------- stats helpers ------------------------------ #
def _pearson(xs, ys):
    import numpy as np
    if len(xs) < 3:
        return float("nan")
    x, y = np.asarray(xs, float), np.asarray(ys, float)
    if x.std() == 0 or y.std() == 0:
        return float("nan")
    return float(np.corrcoef(x, y)[0, 1])


def _spearman(xs, ys):
    import numpy as np
    if len(xs) < 3:
        return float("nan")

    def rank(v):
        order = np.argsort(v, kind="mergesort")
        r = np.empty(len(v), float)
        r[order] = np.arange(len(v), dtype=float)
        return r
    return _pearson(rank(np.asarray(xs, float)), rank(np.asarray(ys, float)))


def build_grid(smoke, kv_hbm_gb, rates):
    # Stable regime: 48 GB so all requests complete and wait is single-digit s.
    # Contended regime: 32 GB forces more eviction so the oracle's reload-hiding
    # has something to act on. Report both; the contrast IS the finding.
    long_frac = 0.3
    seeds = [0, 1] if smoke else [0, 1, 2, 3, 4]
    n_requests, max_time = 32, 15000.0
    tasks = [(p, long_frac, sd, kv_hbm_gb, rate, n_requests, max_time, LONG_MIN_S, LONG_MAX_S)
             for p in POLICIES for rate in rates for sd in seeds]
    meta = {"long_fracs": [long_frac], "seeds": seeds, "rates": rates,
            "n_requests": n_requests, "max_time": max_time, "kv_hbm_gb": kv_hbm_gb,
            "long_min_s": LONG_MIN_S, "long_max_s": LONG_MAX_S,
            "policies": POLICIES, "trace_path": TRACE_PATH}
    return tasks, meta


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--smoke", action="store_true")
    ap.add_argument("--out", default="results/tooltime_ttft_sweep.json")
    ap.add_argument("--hbm", type=float, default=48.0)
    ap.add_argument("--rates", type=float, nargs="+", default=[0.03, 0.06])
    ap.add_argument("--workers", type=int, default=None)
    args = ap.parse_args()

    tasks, meta = build_grid(args.smoke, args.hbm, args.rates)
    print(f"Running {len(tasks)} sims "
          f"({len(meta['policies'])}p x {len(meta['long_fracs'])}frac x {len(meta['seeds'])}seed)...")

    sys_rows, corr_pool = [], {}  # corr_pool[(policy, rate)] = list of (tool_len, ttft, wait)
    with ProcessPoolExecutor(max_workers=args.workers) as ex:
        for i, (key, system, rows) in enumerate(ex.map(run_one, tasks), 1):
            sys_rows.append({**key, **system})
            corr_pool.setdefault((key["policy"], key["rate"]), []).extend(rows)
            print(f"[{i}/{len(tasks)}] {key['policy']:<18} rate={key['rate']} "
                  f"seed={key['seed']} done={system['done']}/{key['n_requests']} "
                  f"mkspan={system['makespan_done_s']:.0f} meanWait={system['mean_wait']:.2f}s "
                  f"meanStall={system['mean_stall']*1e3:.1f}ms evict={system['total_evictions']} "
                  f"turns={len(rows)}")

    # Correlations (pooled across seeds) per (policy, rate).
    corr_rows = []
    for (policy, rate), rr in sorted(corr_pool.items()):
        tl = [r[0] for r in rr]; ttft = [r[1] for r in rr]; wait = [r[2] for r in rr]
        stall = [r[3] for r in rr]
        corr_rows.append({
            "policy": policy, "rate": rate, "n_turns": len(rr),
            "pearson_ttft": _pearson(tl, ttft), "spearman_ttft": _spearman(tl, ttft),
            "pearson_wait": _pearson(tl, wait), "spearman_wait": _spearman(tl, wait),
            "spearman_stall": _spearman(tl, stall),
        })

    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps({
        "meta": meta, "system": sys_rows, "correlations": corr_rows,
        "turn_rows": {f"{p}|{rate}": v for (p, rate), v in corr_pool.items()},
    }, indent=2))
    print(f"\nWrote system+correlation+turn rows -> {out}")

    _print_summary(sys_rows, corr_rows, meta)


def _print_summary(sys_rows, corr_rows, meta):
    import statistics as st

    rates = meta["rates"]

    def cell(pred_rows, key, pol, rate, fmt, agg=st.median):
        v = [r[key] for r in pred_rows if r["policy"] == pol and r["rate"] == rate]
        return (fmt % agg(v)) if v else " " * len(fmt % 0)

    print("\n== Correlation: tool-call length vs reload STALL (Spearman, pooled) ==")
    print("  (the oracle's actual lever; expected more negative/structured than LRU)")
    print("  " + "policy".ljust(20) + "".join(f"rate={r:<7}" for r in rates))
    for p in meta["policies"]:
        cells = [next((f"{c['spearman_stall']:<+12.3f}" for c in corr_rows
                       if c["policy"] == p and c["rate"] == r), " " * 12) for r in rates]
        print("  " + p.ljust(20) + "".join(cells))

    print("\n== Correlation: tool-call length vs re-admission WAIT (Spearman, pooled) ==")
    print("  " + "policy".ljust(20) + "".join(f"rate={r:<7}" for r in rates))
    for p in meta["policies"]:
        cells = [next((f"{c['spearman_wait']:<+12.3f}" for c in corr_rows
                       if c["policy"] == p and c["rate"] == r), " " * 12) for r in rates]
        print("  " + p.ljust(20) + "".join(cells))

    print("\n== System: median completions / mean TTFT (s) / mean stall (ms) ==")
    print("  " + "policy".ljust(20) + "".join(f"rate={r:<7}" for r in rates))
    for p in meta["policies"]:
        cells = []
        for r in rates:
            done = cell(sys_rows, "done", p, r, "%.0f")
            ttft = cell(sys_rows, "ttft_mean", p, r, "%.2f")
            stall = [1e3 * x["mean_stall"] for x in sys_rows if x["policy"] == p and x["rate"] == r]
            cells.append(f"{done}/{ttft}s/{st.median(stall):.0f}ms".ljust(12))
        print("  " + p.ljust(20) + "".join(cells))

    print("\n== oracle - LRU gap (median, negative = oracle better) ==")
    for oracle, lru in PAIRS:
        for metric, fmt, scale, unit in [("ttft_mean", "%+.3f", 1.0, "s"),
                                         ("mean_stall", "%+.1f", 1e3, "ms")]:
            cells = []
            for r in rates:
                o = [x[metric] for x in sys_rows if x["policy"] == oracle and x["rate"] == r]
                l = [x[metric] for x in sys_rows if x["policy"] == lru and x["rate"] == r]
                cells.append((f"{fmt % (scale*(st.median(o) - st.median(l)))}{unit}").ljust(12)
                             if o and l else " " * 12)
            print(f"  {oracle[:16]:<16}-{lru[:14]:<14} [{metric:<10}]" + "".join(cells))


if __name__ == "__main__":
    main()
