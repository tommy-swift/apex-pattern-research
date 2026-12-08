#!/usr/bin/env python3
"""
Grid search over drop-stop parameters (see ``apex/drop_stop.py``).

Input is the per-trade lifecycle log written by the backtest
(``layer3_full_lifecycle.csv``: every trade that passed the filters and the
allocation cap, with entry/exit time, price change and filter source). The
simulator replays those trades as a stream of entry/exit events, applying:

  * entry-time position sizing (6% of equity, 12% for 'both'-filter trades, 10x)
  * fees on notional, loss capped at collateral
  * drop-stop trigger checks on real-trade exits, resume checks on virtual exits
  * the same 80% allocation cap on virtual trades as on real ones (the V1
    optimizer skipped this, so paused virtual equity could spiral to zero and
    never resume. That's a bug class the live bot later hit as well)

1,225 parameter combinations (5 x 7 x 5 x 7), ranked by compounded capital,
run in parallel across CPU cores.

Post-mortem note: the production run optimized on 2022-2025, including 2025,
the filters' "validation" year.
So the full system was never scored on data it hadn't been tuned on until the
2021 and Oct 2025-Sep 2026 tests, and it failed both. The production
parameters rank #39 of 1,225 here (top 4%). They were deliberately NOT re-tuned after
the out-of-sample failure: that would just fit a second layer to the same noise.

Usage
  python research/optimize_drop_stop.py run_2022/layer3_full_lifecycle.csv \
        run_2023/layer3_full_lifecycle.csv ... [--workers 8]
"""

import argparse
import os
import sys
from concurrent.futures import ProcessPoolExecutor, as_completed

import pandas as pd

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), '..'))
from apex.drop_stop import area_balanced_slope  # noqa: E402

INITIAL_CAPITAL = 30000.0
COLLATERAL_PCT_STANDARD = 0.06   # single-filter trades
COLLATERAL_PCT_BOTH = 0.12       # trades passing both bucket and geometry filters
MAX_ALLOCATION_PCT = 0.80
LEVERAGE = 10
TOTAL_FEE_RATE = 0.002

TRIGGER_DAYS_GRID = [14, 21, 30, 45, 60]
TRIGGER_SLOPE_GRID = [-0.5, -0.8, -1.0, -1.2, -1.5, -2.0, -2.5]
RESUME_DAYS_GRID = [7, 14, 21, 30, 45]
RESUME_SLOPE_GRID = [0.3, 0.5, 0.8, 1.0, 1.5, 2.0, 3.0]

_TRADES = None  # per-worker cache


def simulate_with_drop_stop(trades_df,
                            trigger_days, trigger_slope,
                            resume_days, resume_slope):
    """
    Simulate trading with drop-stop using realistic virtual trade handling:
    - Entry-time sizing for all trades (real and virtual)
    - 80% virtual allocation tracking during pause
    - PnL from raw pct_change with proper fee calculation
    - Resume only checked on virtual trade exits
    """

    # Build chronological event list
    events = []
    for idx, row in trades_df.iterrows():
        entry_time = row['entry_time']
        exit_time = row['exit_time']
        filter_source = str(row.get('filter_source', 'bucket')).strip()

        collateral_pct = COLLATERAL_PCT_BOTH if filter_source == 'both' else COLLATERAL_PCT_STANDARD

        events.append({
            'time': entry_time,
            'type': 'entry',
            'idx': idx,
            'collateral_pct': collateral_pct,
        })
        events.append({
            'time': exit_time,
            'type': 'exit',
            'idx': idx,
            'pct_change': row['pct_change'],
            'collateral_pct': collateral_pct,
            'exit_reason': row.get('exit_reason', ''),
        })

    # Sort: by time, exits before entries at same timestamp
    events.sort(key=lambda e: (e['time'], 0 if e['type'] == 'exit' else 1))

    # State
    capital = INITIAL_CAPITAL
    capital_history = []
    current_peak = INITIAL_CAPITAL
    current_peak_time = None

    drop_stop_active = False
    drop_stop_trigger_time = None
    virtual_capital = 0.0
    virtual_capital_low = None
    virtual_capital_low_time = None
    virtual_capital_history = []

    # Virtual allocation tracking in DOLLARS (matches live/replay: gated at 80% of current virtual_capital)
    virtual_allocated_dollars = 0.0

    # Track open trades
    open_trades = {}  # idx -> {is_virtual, collateral_pct, entry_collateral, ...}

    # Results tracking
    real_trades = []
    pause_count = 0
    current_year = None
    year_end_capital = {}

    # Seed capital history at start of data
    if len(trades_df) > 0:
        first_time = trades_df['entry_time'].min()
        capital_history = [(first_time, capital)]
        current_peak_time = first_time

    for event in events:
        current_time = event['time']
        event_year = current_time.year
        idx = event['idx']

        # Year boundary reset
        if current_year is not None and event_year != current_year:
            year_end_capital[current_year] = capital

            # Each year is scored as an independent run: reset drop-stop state
            drop_stop_active = False
            drop_stop_trigger_time = None
            virtual_capital = 0.0
            virtual_capital_low = None
            virtual_capital_low_time = None
            virtual_capital_history = []
            virtual_allocated_dollars = 0.0

            # Reset peak to current capital for new year
            current_peak = capital
            current_peak_time = current_time

            # Clear open virtual trades (year boundary closes everything)
            for tid in list(open_trades.keys()):
                if open_trades[tid].get('is_virtual', False):
                    del open_trades[tid]

        current_year = event_year

        if event['type'] == 'entry':
            collateral_pct = event['collateral_pct']

            if drop_stop_active:
                # Entry-time sizing from current virtual capital
                entry_collateral = virtual_capital * collateral_pct
                entry_leveraged = entry_collateral * LEVERAGE

                # 80% gate is on DOLLARS vs current virtual capital (matches live/replay)
                if virtual_allocated_dollars + entry_collateral > virtual_capital * MAX_ALLOCATION_PCT:
                    continue  # Skip — virtual allocation full

                open_trades[idx] = {
                    'is_virtual': True,
                    'collateral_pct': collateral_pct,
                    'entry_collateral': entry_collateral,
                    'entry_leveraged': entry_leveraged,
                }
                virtual_allocated_dollars += entry_collateral

            else:
                # Real trade — entry-time sizing from real capital
                entry_collateral = capital * collateral_pct
                entry_leveraged = entry_collateral * LEVERAGE

                open_trades[idx] = {
                    'is_virtual': False,
                    'collateral_pct': collateral_pct,
                    'entry_collateral': entry_collateral,
                    'entry_leveraged': entry_leveraged,
                }

        elif event['type'] == 'exit':
            if idx not in open_trades:
                continue

            trade_info = open_trades[idx]
            is_virtual = trade_info['is_virtual']
            pct_change = event['pct_change']
            collateral_pct = trade_info['collateral_pct']

            # Compute PnL from stored entry-time values
            entry_collateral = trade_info['entry_collateral']
            entry_leveraged = trade_info['entry_leveraged']
            gross_pnl = entry_leveraged * pct_change
            fees = entry_leveraged * TOTAL_FEE_RATE
            net_pnl = gross_pnl - fees

            # Cap loss at collateral
            if net_pnl < -entry_collateral:
                net_pnl = -entry_collateral

            if not is_virtual:
                # Real trade exit
                capital += net_pnl
                capital_history.append((current_time, capital))

                # Update peak
                if capital > current_peak:
                    current_peak = capital
                    current_peak_time = current_time

                real_trades.append({
                    'year': current_time.year,
                    'pnl': net_pnl,
                    'exit_reason': event.get('exit_reason', ''),
                })

                # Check drop-stop trigger (only on real trade exits)
                if not drop_stop_active and current_peak_time is not None:
                    days_since_peak = (current_time - current_peak_time).total_seconds() / 86400

                    if days_since_peak >= trigger_days:
                        slope = area_balanced_slope(
                            capital_history, current_peak_time, current_time
                        )
                        if slope is not None and slope <= trigger_slope:
                            drop_stop_active = True
                            drop_stop_trigger_time = current_time
                            virtual_capital = capital
                            virtual_capital_low = capital
                            virtual_capital_low_time = current_time
                            virtual_capital_history = [(current_time, virtual_capital)]
                            virtual_allocated_dollars = 0.0
                            pause_count += 1

            else:
                # Virtual trade exit
                virtual_capital += net_pnl

                # Free virtual allocation (dollar amount from entry)
                virtual_allocated_dollars -= entry_collateral

                # Track virtual low
                if virtual_capital_low is None or virtual_capital < virtual_capital_low:
                    virtual_capital_low = virtual_capital
                    virtual_capital_low_time = current_time

                virtual_capital_history.append((current_time, virtual_capital))

                # Check resume (ONLY on virtual trade exits)
                if virtual_capital_low_time is not None:
                    days_since_low = (current_time - virtual_capital_low_time).total_seconds() / 86400

                    if days_since_low >= resume_days:
                        slope = area_balanced_slope(
                            virtual_capital_history,
                            virtual_capital_low_time,
                            current_time
                        )
                        if slope is not None and slope >= resume_slope:
                            # Resume
                            drop_stop_active = False
                            drop_stop_trigger_time = None
                            virtual_capital_low = None
                            virtual_capital_low_time = None
                            virtual_capital_history = []
                            virtual_allocated_dollars = 0.0

                            # Close remaining open virtual trades
                            for tid in list(open_trades.keys()):
                                if open_trades[tid].get('is_virtual', False):
                                    del open_trades[tid]

            if idx in open_trades:
                del open_trades[idx]

    # Save final year capital
    if current_year is not None:
        year_end_capital[current_year] = capital

    # Compute per-year stats
    results = {}
    for year in sorted(trades_df['entry_time'].dt.year.unique()):
        year_real = [t for t in real_trades if t['year'] == year]
        year_all = trades_df[trades_df['entry_time'].dt.year == year]

        wins = sum(1 for t in year_real if 'Take Profit' in str(t.get('exit_reason', '')))
        total = len(year_real)
        wr = (wins / total * 100) if total > 0 else 0

        all_total = len(year_all)

        results[year] = {
            'after_trades': total,
            'after_wr': wr,
            'before_trades': all_total,
            'final_capital': year_end_capital.get(year, INITIAL_CAPITAL),
        }

    return results, pause_count


def _init_worker(trades):
    global _TRADES
    _TRADES = trades


def run_combination(params):
    td, ts, rd, rs = params
    results, pauses = simulate_with_drop_stop(_TRADES, td, ts, rd, rs)
    years = sorted(results)
    final = results[years[-1]]['final_capital']
    return {
        'trigger_days': td, 'trigger_slope': ts, 'resume_days': rd, 'resume_slope': rs,
        'final_capital': final,
        'total_return_pct': (final / INITIAL_CAPITAL - 1) * 100,
        'total_trades': sum(results[y]['after_trades'] for y in years),
        'avg_wr': sum(results[y]['after_wr'] for y in years) / len(years),
        'pause_count': pauses, 'results': results,
    }


def load_trades(paths):
    frames = []
    for p in paths:
        df = pd.read_csv(p)
        df['entry_time'] = pd.to_datetime(df['entry_time']).dt.tz_localize(None)
        df['exit_time'] = pd.to_datetime(df['exit_time']).dt.tz_localize(None)
        df['pct_change'] = df['pct_change'].astype(float)
        frames.append(df)
        print(f"  {p}: {len(df)} trades")
    return pd.concat(frames, ignore_index=True).sort_values('entry_time').reset_index(drop=True)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument('lifecycle_csvs', nargs='+')
    ap.add_argument('--workers', type=int, default=min(24, os.cpu_count() or 1))
    ap.add_argument('--top', type=int, default=20)
    args = ap.parse_args()

    trades = load_trades(args.lifecycle_csvs)
    grid = [(td, ts, rd, rs) for td in TRIGGER_DAYS_GRID for ts in TRIGGER_SLOPE_GRID
            for rd in RESUME_DAYS_GRID for rs in RESUME_SLOPE_GRID]
    print(f"\n{len(trades)} trades, {len(grid)} parameter combinations, {args.workers} workers\n")

    out = []
    with ProcessPoolExecutor(args.workers, initializer=_init_worker, initargs=(trades,)) as ex:
        for i, f in enumerate(as_completed([ex.submit(run_combination, p) for p in grid]), 1):
            out.append(f.result())
            if i % 100 == 0 or i == len(grid):
                print(f"  {i}/{len(grid)}")

    out.sort(key=lambda r: r['final_capital'], reverse=True)
    print(f"\nTop {args.top} by compounded capital")
    for i, r in enumerate(out[:args.top], 1):
        print(f"#{i:<3} trigger {r['trigger_slope']:+.1f}%/d over {r['trigger_days']:>2}d | "
              f"resume {r['resume_slope']:+.1f}%/d over {r['resume_days']:>2}d | "
              f"${r['final_capital']:>14,.0f} | {r['total_trades']} tr | "
              f"avg WR {r['avg_wr']:.1f}% | pauses {r['pause_count']}")
        for y, yr in r['results'].items():
            print(f"       {y}: ${yr['final_capital']:>12,.0f}  {yr['after_wr']:.1f}% WR  "
                  f"{yr['after_trades']}/{yr['before_trades']} trades")


if __name__ == '__main__':
    main()
