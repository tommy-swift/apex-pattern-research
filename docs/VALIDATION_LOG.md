# Validation log: making two engines agree

The full bot has two ways to run the strategy over history:

| | Backtest | Replay |
|---|---|---|
| What it is | Research engine in one module | The **production bot, unmodified**, fed historical candles one 4h tick at a time |
| Speed | Minutes per year | Hours per year |
| Purpose | Iterate on ideas | Prove the live code does what the backtest says |

If they disagree, one of them is wrong, and you don't know which numbers to believe.
I made agreement a hard gate before any out-of-sample test was allowed to count.
Every divergence got a root cause, not a tolerance.

**End state:** 97–100% trade overlap in every year from 2021 to 2025, 85% in the
2025–26 out-of-sample window (all of that gap traced to one pause/resume timing
difference). Exit reasons agree on 100% of matched trades, and PnL is identical on
>99% of them. Reproduce with `research/compare_engines.py`.

| Window | Backtest trades / WR | Replay trades / WR | Overlap |
|---|---|---|---|
| 2021 | 599 / 44.9% | 599 / 44.9% | 100.0% |
| 2022 | 516 / 55.0% | 517 / 55.1% | 99.8% |
| 2023 | 677 / 50.4% | 683 / 50.7% | 98.2% |
| 2024 | 793 / 52.7% | 771 / 52.4% | 97.2% |
| 2025 | 630 / 54.8% | 630 / 54.8% | 100.0% |
| Oct 2025 – Sep 2026 | 841 / 45.9% | 720 / 46.3% | 85.1% |

---

## Bugs found, in the order they were found

Each one was found because the two engines disagreed. None would have shown up
looking at either engine alone.

### 1. Allocation tracking keyed on `id()`. Backtest, Mar 2026
The 80% max-allocation cap tracked open trades by Python object `id()`. CPython reuses
ids after garbage collection, so closed trades were silently "re-opened" in the
ledger and the cap was enforced against the wrong numbers. **Every backtest before the
fix was re-run**, and the drop-stop parameters were re-optimised. Trade counts dropped
once the cap was actually enforced.

### 2. Pattern queue key collision. Live engine, Jan 2026
Pending patterns were keyed `{coin}_{D_time}`. Two patterns sharing a D point but with
different X points overwrote each other, so ~93 trades per year vanished from the replay.
Fixed by keying on the full pattern id.

### 3. Inverted trades validated against the wrong take-profit. Live engine
For continuation ("inverted") trades, the engine checked the minimum-TP-distance rule
on the *inverted* TP, while the backtest checks the *reversal* TP and then flips
direction. That under-detected inverted trades by 30–40% in live/replay.

### 4. Per-coin clocks in replay. Replay data feed, Jun 2026
Replay advanced each coin through its own CSV independently. A coin listed mid-year
and BTC could be months apart in real time while being processed as "the same bar",
and that corrupted every cross-coin quantity (BTC-change feature, drop-stop timers).
The tell was a log line reporting `Days since low: 100.5` in the same millisecond as
a fresh low being recorded.
**Fix:** one global timestamp clock over the union of all coins' bars. Each tick
delivers only the coins that have a candle at that timestamp. That's exactly how
live data arrives. Trade-count gap went from 21% to 3%, and the pause-count gap from 4 to 1.

### 5. Bars-since-entry overcounted across data gaps. Live engine, Jun 2026
A side-effect of fix #4: open positions were aged on every *global* tick, but a coin
with missing candles doesn't get a candle on every tick. Positions on gappy coins aged
too fast and hit the time-based TP adjustment early. Fixed by aging only positions
whose coin produced a candle this tick.

### 6. Multiple positions on one reversal point. Live engine, Sep 2026 *(live-money risk)*
Several XABCD patterns can share one D point and complete on different bars (the
confirmation lag depends on XA length). The backtest had a guard: one open trade per
D point per coin. The live engine didn't, so it could open 2–3 identical positions
at the same price on the same signal, multiplying the loss.
Found by an offline reconstruction that mapped every replay trade back to its D index
before spending 10 hours on a re-run.

### 7. Virtual-capital deadlock. Live engine, Sep 2026 *(live-money risk)*
While paused, the drop-stop keeps paper-trading so it can decide when to resume. Two
running counters tracked the same paper balance and drifted apart. One of them hit
$0, every paper trade was then rejected for "insufficient capital", the resume check
never ran again, and **the bot stayed paused forever**. The 2025 replay paused in
March and never traded again.
**Fix:** delete the counter. Allocated paper capital is now derived from the open
paper positions each time it's needed, so it can't drift. That removes the whole
class of bug rather than patching one leak.

### 8. One-bar exit blindness. Backtest, Sep 2026
The backtest's per-bar loop ran *gather → exits → activate → scan*. A trade created
on bar N was activated on N+1, *after* that bar's exit check, so its first exit check
was N+2. The backtest therefore had **zero** trades with a 1-bar hold in any year,
while the replay had 57–72 per year. Reordered to *exits → scan → gather → activate*.
Exit prices on the previously-flipping trades now match the replay to the digit.
**Every backtest result before this fix was treated as stale and re-run.**

---

## What was ruled out (so nobody re-chases it)

- **Scanner warm-up state.** Cold-start and 360-bar-lookback scanners produce
  identical patterns. Verified on LPT/USD. The scanner is causal (see `tests/`).
- **The "trading pause disabled" log line.** That's a system-health check that's
  hard-coded off. It has nothing to do with the drop-stop.
- **Data vintage.** Two fetches of the same history disagreed on 24% of 2024 candles
  (exchange revisions). No comparison ever mixes data folders.

## The lesson I'd generalise

The bugs that mattered most (#6, #7) were in the live path, and the backtest was
"right". If I'd only had a backtest, I'd have shipped a bot that stacks duplicate
positions and can lock itself out permanently. Building the replay harness, the
production code running on historical time, cost weeks. It was the most valuable
thing in the project.
