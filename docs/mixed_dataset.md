# Mixed-tool-length agent-trace dataset

*Curated 2026-11-18. Generator: `sim/tools/build_mixed_dataset.py`.*

## Why

The workload builder (`sim/coop_sim.py:build_workload`) samples from a single
trace family, and real agent traces top out at ~5 min/tool-call
(`exgentic_swebench` tool_max p95 = 300 s; see `docs/tooltime_vs_ttft_findings.md`
and the `trace-inventory` note). That leaves the **tool-call length / idle-slack**
axis flat: nothing idles long enough for KV-residency and reload stall to matter.

The tool-time study found the oracle's reload-stall lever invisible because
admission *wait* swamped it, and Kostas' `fair_admission_findings.ipynb` shows a
**fair scheduler removes the admission-wait tail**. A mixed long-tool-call
workload is the regime where slack-aware replacement could finally show up: a long
idle evicts the KV for minutes, so the just-in-time reload stall becomes a real
share of a now-small TTFT. This dataset supplies that controlled short/long mix.

## What it is

`data/external_traces/mixed_toollen.jsonl` — same schema
`load_openhands_traces` reads, so `run_coop_experiments.py` / `build_workload`
can point `TRACE` straight at it. Composition (`*.meta.json` sidecar, default run):

- **143 real sessions**, each used once: 79 `exgentic_swebench` + 64
  `exgentic_browsecompplus`.
- **30 % "long" tier**: one synthetic tool call of 10–30 min (uniform) injected
  into a **non-final** iter, so the session's KV must survive the long idle.
- **70 % "short" tier**: left as the real trace (sub-second to 5-min calls).
- Realized tool_max now spans up to ~29 min vs the 5-min real cap; `tool_sum`
  median ~370 s, max ~2185 s.

Each session carries analysis-only keys the loader ignores: `tier`
(`short`/`long`), `injected_s` (the injected duration, 0 for short),
`source_family`.

## Regenerate / sweep

```bash
# default (long_frac=0.3, 10–30 min, both families, seed 0)
python3 sim/tools/build_mixed_dataset.py

# sweep the mix / length / source
python3 sim/tools/build_mixed_dataset.py \
  --families exgentic_swebench exgentic_browsecompplus \
  --long-frac 0.5 --long-min-s 300 --long-max-s 3600 \
  --pool-size 300 --seed 1 \
  --out data/external_traces/mixed_toollen_f50.jsonl
```

Each source session can appear as both tiers across seeds, which controls for
session identity when correlating TTFT / stall against injected length.

## Use it

Point an experiment at the file:

```python
# sim/run_coop_experiments.py
TRACE = "data/external_traces/mixed_toollen.jsonl"
```

or pass the path through `run_coop_sim(... trace_path=...)` /
`sim/tools/sweep_tooltime_ttft.py`. The intended first experiment: oracle vs LRU
replacement **under the fair scheduler** on this dataset, reporting reload-stall
and **p99 turn latency** (not just TTFT — TTFT is gameable by preemption).

## Caveats

- Long calls are **synthetic** injection into real traces, not observed
  long-horizon tasks. This varies tool-call *length*, not session *horizon*
  (turn count). A real short-task family (τ-bench) would need ingestion first;
  see the `trace-inventory` note.
- Only two families are sim-ready today; `taubench_sample`, `opencode_sample`,
  `miniswe_sample` are raw per-turn logs needing a tokenize + tool-time-from-
  timestamp ingestion step.
