# Tool-Call Length vs Inter-Turn TTFT — Findings

*Study of whether tool-call duration correlates with inter-turn TTFT, and whether
the slack-aware oracle exploits it. Run 2026-11-18.*

## Question

Does the average tool-call length of an agent session correlate with its
inter-turn TTFT (`t_first_token − τ_tool_finish`), and does the oracle's
slack-aware eviction/JIT-reload turn that relationship to its advantage?

## Method

- **Workload (heterogeneous long-horizon).** Real SWE-bench traces top out at
  ~5 min/call, so long calls are injected synthetically: `build_workload` in
  `sim/tools/sweep_tooltime_ttft.py` gives one injected 10–30 min tool call to a
  `long_frac=0.3` fraction of sessions, leaving the rest at their real
  sub-second durations. This creates the short/long mix the oracle's victim
  selection is meant to exploit.
- **Policies (oracle vs matched reactive-LRU baseline).**
  Full-Conv Oracle ↔ Baseline Full LRU; Paged Oracle (JIT) ↔ Naive Paged LRU.
- **Two regimes, 5 seeds each, rates 0.03 & 0.06, 32 requests.**
  - 48 GB HBM — *stable* (all requests complete, wait is single-digit seconds).
  - 32 GB HBM — *contended* (more eviction, so the oracle's reload-hiding has
    something to act on).
- **Instrumentation added.** `scheduler_sim.py` stamps each call's scheduled
  length (`_cur_tool_len`) at `tool_done` push (survives the eviction-time
  `parked_at` reset); `TTFTTrackerMixin.turn_ttft_rows` records per-turn
  `(runtime_id, tool_len, ttft, wait, stall, prefill)`.
- Reproduce: `python3 sim/tools/sweep_tooltime_ttft.py --hbm {48,32} --rates 0.03 0.06`
  then `python3 sim/tools/plot_tooltime_ttft.py results/tooltime_ttft_{48,32}gb.json`.

## Results

**1. The correlation is weak and policy-independent.** Spearman ρ(tool-call
length, TTFT) is ≤ 0.16 everywhere, and is statistically identical between oracle
and LRU:

| regime / rate | Full-Conv Oracle (ρ stall) | Baseline Full LRU (ρ stall) |
| :-- | :-- | :-- |
| 48 GB / 0.03 | +0.059 | +0.059 |
| 48 GB / 0.06 | +0.107 | +0.112 |
| 32 GB / 0.03 | +0.095 | +0.109 |
| 32 GB / 0.06 | +0.162 | +0.150 |

**2. The oracle shows no measurable TTFT advantage.** Median oracle − LRU gap
(negative = oracle better) scatters around zero in both directions:

| pair / regime | TTFT gap (0.03 / 0.06) | reload-stall gap (0.03 / 0.06) |
| :-- | :-- | :-- |
| Full-Conv Oracle − Baseline LRU @ 48 GB | +0.00 s / +0.07 s | −0.5 ms / +1.6 ms |
| Full-Conv Oracle − Baseline LRU @ 32 GB | +0.46 s / −0.42 s | −4.7 ms / +7.8 ms |
| Paged Oracle − Naive Paged LRU @ 32 GB | +0.06 s / −0.15 s | −7.3 ms / **+115 ms** |

**3. Why: inter-turn TTFT is ~95–99% FIFO re-admission wait.** The reload stall
the oracle optimizes is 1–6% of TTFT (see
`results/plots/tooltime_*_fig2_ttft_composition.png`). The dominant term is
re-admission wait, gated by the **FIFO/FCFS admission scheduler**
(`_vllm_reconcile`, head-of-line blocking, no skip-ahead) — which oracle and LRU
share, since they differ only in *eviction*, not *admission*.

**4. The Paged Oracle thrashes** under contention (its proactive-JIT reload
evicts other sessions to make room, cascading): +115 ms worse stall than its LRU
baseline at rate 0.06. The Full-Conv Oracle is well-behaved but gains nothing.

## Conclusion

In every regime tested, tool-call length correlates only weakly with inter-turn
TTFT (ρ ≤ 0.16), and that weak relationship is the same under the oracle as under
blind LRU. The slack-aware oracle provides **no measurable TTFT benefit**,
because (a) inter-turn TTFT is dominated by FIFO re-admission wait, which the
oracle does not touch, and (b) the PCIe reload stall it *does* optimize is a tiny
fraction of TTFT and — at these horizons — already hidden by reactive reload,
since slack ≫ reload RTT for long calls regardless of policy.

The oracle's reload-timing lever only matters where reload stall is a large share
of TTFT, which never occurs: light load → nothing is evicted (no stall); heavy
load → wait explodes and swamps the stall. **To make the oracle win, its
knowledge must drive admission, not just eviction** (e.g. return-time-aware /
shortest-remaining admission to relax FIFO head-of-line blocking).

### Caveat / correction

An earlier 2-seed probe suggested the oracle cut reload stall 5–15% at long
horizons. That did **not** survive 5 seeds — it was seed noise. Seed variance is
high here: at rate 0.03, some seeds evict ~1–12 blocks (no contention) while
others evict ~300–500. All numbers above are 5-seed medians.
