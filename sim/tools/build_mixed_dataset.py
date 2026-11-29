#!/usr/bin/env python3
"""Curate a mixed-tool-length agent-trace dataset.

Motivation
----------
The sim's workload builder (``sim/coop_sim.py:build_workload``) samples sessions
from a *single* trace file, and real agent traces top out at ~5 min/tool-call
(see ``docs/tooltime_vs_ttft_findings.md`` and the ``swebench-traces`` note).
That makes the KV-residency / reload-stall axis invisible: nothing idles long
enough for slack-aware replacement to matter.

This tool builds a *mixed* dataset that varies **tool-call length (idle/slack)**:
real short/medium calls, plus a controlled ``long_frac`` fraction of sessions
carrying one synthetic long (default 10-30 min) tool call injected into a
non-final iter, so the session's KV must survive a long idle. The spread of
injected lengths (uniform in ``[long_min_s, long_max_s]``) gives a continuous
axis to correlate TTFT / reload-stall against, and to pair with the fair
scheduler (``sim/coop_sim.py``), where the admission-wait tail no longer swamps
the reload stall.

Output is the exact schema ``sim/verify_evictions.py:load_openhands_traces``
reads (``{session_id, iters:[{tokens_added, gen_tokens, tool_time,
ctx_tokens}]}``), so ``run_coop_experiments.py`` / ``build_workload`` can point
``TRACE`` straight at it. Extra per-session keys (``tier``, ``injected_s``,
``source_family``) are ignored by the loader and kept for analysis.

Each source session is used once (a faithful curated set); ``--pool-size``
upsamples by resampling with replacement if a larger pool is wanted. A
``.meta.json`` sidecar records the realized composition.

Example
-------
    python3 sim/tools/build_mixed_dataset.py \
        --families exgentic_swebench exgentic_browsecompplus \
        --long-frac 0.3 --long-min-s 600 --long-max-s 1800 --seed 0 \
        --out data/external_traces/mixed_toollen.jsonl
"""
from __future__ import annotations

import argparse
import json
import os
import random
import statistics as st

DATA_DIR = "data/external_traces"


def read_sessions(family: str) -> list[dict]:
    """Read one family's jsonl as raw session dicts (all iter fields preserved)."""
    path = family if family.endswith(".jsonl") else os.path.join(DATA_DIR, f"{family}.jsonl")
    if not os.path.exists(path):
        raise FileNotFoundError(path)
    out = []
    with open(path) as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            d = json.loads(line)
            if not d.get("iters"):
                continue  # skip raw / unparsable families (no iters schema)
            d["_family"] = os.path.splitext(os.path.basename(path))[0]
            out.append(d)
    return out


def inject_long_call(session: dict, injected_s: float, rng: random.Random) -> dict:
    """Return a copy with one non-final iter's tool_time set to injected_s.

    Non-final so the KV must stay resident across the long idle (an end-of-run
    long call would never be reloaded). Single-iter sessions get the call on
    their only iter.
    """
    iters = [dict(it) for it in session["iters"]]
    j = rng.randrange(0, len(iters) - 1) if len(iters) > 1 else 0
    iters[j]["tool_time"] = round(float(injected_s), 4)
    out = dict(session)
    out["iters"] = iters
    return out


def session_tool_stats(session: dict) -> tuple[float, float, int]:
    tools = [float(it.get("tool_time", 0) or 0) for it in session["iters"]]
    return sum(tools), (max(tools) if tools else 0.0), len(session["iters"])


def build(families: list[str], long_frac: float, long_min_s: float,
          long_max_s: float, seed: int, pool_size: int | None) -> tuple[list[dict], dict]:
    rng = random.Random(seed)
    source: list[dict] = []
    for fam in families:
        source.extend(read_sessions(fam))
    if not source:
        raise SystemExit("no sim-ready sessions found in the given families")

    # Build the base pool: each real session once, or resample to pool_size.
    if pool_size is None or pool_size == len(source):
        pool = list(source)
        rng.shuffle(pool)
    else:
        pool = [rng.choice(source) for _ in range(pool_size)]

    n_long = round(long_frac * len(pool))
    long_idx = set(rng.sample(range(len(pool)), n_long))

    out: list[dict] = []
    for i, base in enumerate(pool):
        is_long = i in long_idx
        injected = rng.uniform(long_min_s, long_max_s) if is_long else 0.0
        sess = inject_long_call(base, injected, rng) if is_long else dict(base)
        sess["iters"] = [dict(it) for it in sess["iters"]]
        rec = {
            "session_id": f"{base['session_id']}::{'L' if is_long else 'S'}{i:04d}",
            "source_family": base.get("_family", "unknown"),
            "tier": "long" if is_long else "short",
            "injected_s": round(injected, 4),
            "iters": [
                {
                    "tokens_added": it.get("tokens_added", 0),
                    "gen_tokens": it.get("gen_tokens", 0),
                    "tool_time": it.get("tool_time", 0.0),
                    "ctx_tokens": it.get("ctx_tokens", 0),
                }
                for it in sess["iters"]
            ],
        }
        out.append(rec)

    # Composition stats.
    tool_sums = [session_tool_stats(r)[0] for r in out]
    tool_maxs = [session_tool_stats(r)[1] for r in out]
    n_iters = [session_tool_stats(r)[2] for r in out]
    by_fam: dict[str, int] = {}
    for r in out:
        by_fam[r["source_family"]] = by_fam.get(r["source_family"], 0) + 1
    meta = {
        "n_sessions": len(out),
        "realized_long_frac": round(sum(1 for r in out if r["tier"] == "long") / len(out), 4),
        "by_family": by_fam,
        "params": {
            "families": families, "long_frac": long_frac,
            "long_min_s": long_min_s, "long_max_s": long_max_s,
            "seed": seed, "pool_size": pool_size,
        },
        "tool_sum_s": {"median": round(st.median(tool_sums), 1),
                       "max": round(max(tool_sums), 1)},
        "tool_max_s": {"median": round(st.median(tool_maxs), 1),
                       "max": round(max(tool_maxs), 1)},
        "n_iters": {"median": st.median(n_iters), "max": max(n_iters)},
    }
    return out, meta


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--families", nargs="+",
                    default=["exgentic_swebench", "exgentic_browsecompplus"],
                    help="sim-ready families (name or path to .jsonl)")
    ap.add_argument("--long-frac", type=float, default=0.3)
    ap.add_argument("--long-min-s", type=float, default=600.0)   # 10 min
    ap.add_argument("--long-max-s", type=float, default=1800.0)  # 30 min
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--pool-size", type=int, default=None,
                    help="resample to this many sessions (default: each source once)")
    ap.add_argument("--out", default=os.path.join(DATA_DIR, "mixed_toollen.jsonl"))
    args = ap.parse_args()

    out, meta = build(args.families, args.long_frac, args.long_min_s,
                      args.long_max_s, args.seed, args.pool_size)

    os.makedirs(os.path.dirname(args.out), exist_ok=True)
    with open(args.out, "w") as f:
        for rec in out:
            f.write(json.dumps(rec) + "\n")
    meta_path = os.path.splitext(args.out)[0] + ".meta.json"
    with open(meta_path, "w") as f:
        json.dump(meta, f, indent=2)

    print(f"wrote {len(out)} sessions -> {args.out}")
    print(f"meta  -> {meta_path}")
    print(json.dumps(meta, indent=2))


if __name__ == "__main__":
    main()
