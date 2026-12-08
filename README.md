# APEx: harmonic-pattern trading research

**APEx** (Algorithmic Pattern Execution) is an automated crypto trading system I
built: it detects five-point XABCD swing patterns across 189 coins, filters them,
sizes positions, and executes 10x perpetual trades on-chain (Gains Network on
Arbitrum). The full bot is about 32,000 lines of Python plus 20,000 lines of
research scripts.

**The bottom line: the strategy doesn't work, and I didn't deploy it.** It was
profitable in all four years it was developed on, and then lost 80% and 92% in the
two windows it had never seen. This repo is the subset of the project that shows how
I reached a "no" I could trust: the core detection code, the research pipeline that
produced the overfit, and the validation work that caught it.

![Equity by test window](results/equity_by_window.svg)

| Window | Role | Trades | Win rate | Profit factor | Return |
|---|---|---:|---:|---:|---:|
| 2021 | **out-of-sample** (before all training data) | 599 | 44.9% | 0.84 | **−80%** |
| 2022 | training | 516 | 55.0% | 1.35 | +394% |
| 2023 | training | 677 | 50.4% | 1.09 | +92% |
| 2024 | training | 793 | 52.7% | 1.16 | +654% |
| 2025 | filter selection + drop-stop tuning | 630 | 54.8% | 1.17 | +757% |
| Oct 2025 – Sep 2026 | **out-of-sample** (after all training data) | 841 | 45.9% | 0.77 | **−92%** |

Each window starts from $30K, with 0.2% fees and compounding position sizes. Both
out-of-sample results were reproduced independently by the backtest *and* by the
production bot replaying history (100% and 85% trade overlap). The flat stretches in
the chart are the drop-stop circuit breaker pausing real trading.

---

## The idea

A harmonic pattern is a five-point swing structure X→A→B→C→D. The classic claim is
that price tends to reverse at D. I tested two versions of every pattern: the
**regular** trade (bet on the reversal at D) and the **inverted** trade (bet on
continuation through D), with targets set from the CD leg.

```
  4h candles (189 coins)
        │
        ▼
  PatternScanner ─── causal, one candle at a time, same code live and in backtest
        │                (~5,000 patterns / year)
        ▼
  Filters ────────── bucket filter (market context)  OR  geometry filter (leg ratios)
        │                (~1,000 / year survive)
        ▼
  Sizing & limits ── 6% collateral (12% if both filters agree), 10x, 80% max allocated
        │
        ▼
  Drop-stop ──────── pause real trading when the equity trend turns down,
        │             paper-trade until it turns back up
        ▼
  Execution ──────── on-chain orders, TP/SL management (not included here)
```

## What's in this repo

| Path | What it is |
|---|---|
| [`apex/pattern_scanner.py`](apex/pattern_scanner.py) | The XABCD detector. A per-pattern state machine with pivot re-anchoring. It never reads a future candle, so batch backtest and live incremental mode produce identical output. |
| [`apex/filters.py`](apex/filters.py) | Point-in-time feature extraction (RSI, stochastic, BTC move, weekday) and the bucket and geometry filters, with their frozen training boundaries. **This layer is what overfit.** |
| [`apex/drop_stop.py`](apex/drop_stop.py) | Equity-trend circuit breaker using an area-balanced slope instead of raw drawdown. |
| [`research/optimize_bucket_combination.py`](research/optimize_bucket_combination.py) | Exhaustive search over 8,100 filter combinations. Produced the production filter. |
| [`research/optimize_drop_stop.py`](research/optimize_drop_stop.py) | Parallel 1,225-point grid search of drop-stop parameters over an event-driven portfolio simulator. |
| [`research/compare_engines.py`](research/compare_engines.py) | Trade-by-trade equivalence check between backtest and live-code replay. |
| [`docs/VALIDATION_LOG.md`](docs/VALIDATION_LOG.md) | The 8 bugs that disagreement between the two engines exposed, two of them capable of losing real money. |
| [`tests/test_core.py`](tests/test_core.py) | Causality test for the scanner, plus slope and filter checks. Synthetic data, runs in ~10s. |
| [`examples/scan_csv.py`](examples/scan_csv.py) | Scan any 4h OHLCV CSV and see how each pattern would be filtered. |

Everything in `apex/` was extracted from the production modules and cleaned up
(dead code removed, magic numbers named, documentation written). Before publishing,
I checked it against the originals on real data: identical patterns on BTC, SOL and
DOGE in both batch and incremental-with-window-trimming modes, identical features
and filter decisions, and identical drop-stop simulations across 3,099 trades. The
cleaned bucket optimizer reproduces the original's rank-1 result exactly (7 buckets,
2,980 trades, 53.69%), in 1.5 seconds instead of several minutes.

## Why it failed: a post-mortem

**1. The filter was selected, not discovered.** The bucket optimizer tried 8,100
combinations and kept those with ≥52% win rate in each of four years. 36 passed. With
600–850 trades a year, the standard error on a yearly win rate is about ±2 points, so
a 52% bar is within noise of a coin flip. Search enough subsets and some will clear it
every year by luck. Weekday buckets ("regular longs on Mondays") should have been a
warning sign on their own.

**2. My holdout leaked twice.** 2025 was meant to be the validation year. But the
bucket optimizer required ≥52% *in 2025* to pick a combination, and the drop-stop
optimizer tuned on 2022–2025. So the full system was never scored on data it hadn't
been fit to until 2021 and Oct 2025–Sep 2026. Both said the same thing.

**3. I tested the regime excuse, and it failed.** 2021 was a strong trend year, and
this is a reversal strategy, so "wrong regime" was a plausible excuse. The second
out-of-sample window was a different market and failed almost identically (44.9% vs
45.9% win rate). Regime doesn't explain it.

**4. The circuit breaker has a blind spot.** The drop-stop fired correctly on sharp
drawdowns in both out-of-sample windows, then sat through 8-month slow bleeds. A
−0.5%/day decline never crosses a −1.5%/day trigger. I documented this instead of
re-tuning it, because tuning it against these same trades would just fit a second
layer to the same noise.

### What I'd do differently

- **Establish the raw edge first.** Measure unfiltered pattern performance out of
  sample before building anything on top of it. If the base signal has no edge,
  filters can only find noise.
- **Walk-forward from day one.** Re-fit filters on a rolling window and score only on
  the following period, so every number is out of sample by construction.
- **Lock the holdout physically.** Keep it in a folder the research scripts can't
  read until the final test.
- **Penalise the search.** Report how many configurations were tried, and use a
  multiple-testing-adjusted bar (e.g. a deflated Sharpe ratio) instead of a fixed 52%.

## What I'm proudest of

The validation harness. The live bot can **replay** history through its unmodified
production code path, with one global clock and the same orchestration, sizing,
allocation and circuit breaker as live. I required it to match the research backtest
trade for trade before any result counted. Chasing every disagreement to a root cause
found 8 bugs, including two that would have lost real money: the bot opening 2–3
duplicate positions on one signal, and a deadlock that would have locked it out of
trading permanently after its first pause. Neither was visible from the backtest
alone. Details in [docs/VALIDATION_LOG.md](docs/VALIDATION_LOG.md).

That harness is also why I trust the negative result. When both independent engines
say −80% and −92%, it isn't a bug.

## Running it

```bash
pip install -r requirements.txt
python tests/test_core.py                      # causality + unit checks (~10s)
python examples/scan_csv.py --demo             # scanner + filters on synthetic data
python examples/scan_csv.py COIN_4H.csv --btc BTC_4H.csv   # your own data
```

The research scripts take the CSVs the full backtest produces, for example
`python research/compare_engines.py backtest_trades.csv replay_trades.csv`.

The scanner is written for clarity and exact parity with the live engine, not for
speed. Its pivot lists grow with history, so a one-shot pass slows down as input
grows: about 250 candles/s over 1,000 bars, but about 15/s over 2,190 bars (one year
of 4h data, which takes around 2.5 minutes). The live bot avoids this by scanning
incrementally over a rolling window (`adjust_indices_after_trim`). An obvious next
step would be to prune pivots that can no longer anchor a pattern.

## Not included, on purpose

- **Execution layer.** Wallet handling, on-chain order submission, RPC failover, and
  TP/SL management against the Gains Network contracts.
- **Orchestrator, replay feed and backtest engine.** These are tightly coupled to the
  execution layer. The validation results above come from them.
- **Market data.** The 4h OHLCV history is licensed from CoinAPI and isn't mine to
  redistribute. The summary results are in [`results/`](results/).
