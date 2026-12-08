#!/usr/bin/env python3
"""
Exhaustive search for the bucket-filter combination.

Input: one row per historical trade, with its outcome and its entry-time
features (day_of_week, daily_rsi, stoch_at_d, btc_change_during_pattern,
dist_from_ma200), as produced by the feature-analysis step of the pipeline.

Method
  1. Fit quintile boundaries per feature on the TRAINING years only, separately
     for regular and inverted trades.
  2. Define 13 candidate buckets. Each is one (trade_type, direction, feature
     quintile or weekday) cell that looked profitable in single-feature analysis.
  3. Try every combination of 3-13 buckets (8,100 subsets). A trade passes a
     combination if it falls in ANY of its buckets.
  4. Keep combinations whose win rate is >= MIN_WR in EVERY selection year, and
     rank them by trade count (more trades for the same edge = more robust).

The production filter (``apex/filters.py``) is the rank #1 result: 7 buckets.

Post-mortem note: SELECTION_YEARS includes 2025, the year later reported as the
filter's "validation" year. Requiring >= 52% in 2025 during selection means
2025 was never a clean holdout. That is one of the two leaks that let an
overfit filter through (the other is in ``optimize_drop_stop.py``). Both
untouched windows, 2021 and Oct 2025-Sep 2026, came in at ~45% win rate.

Usage
  python research/optimize_bucket_combination.py trades_with_features.csv [--top 20]
"""

import argparse
from itertools import combinations

import numpy as np
import pandas as pd

TRAIN_YEARS = [2022, 2023, 2024]          # boundaries are fit here
SELECTION_YEARS = [2022, 2023, 2024, 2025]  # combinations are judged here
MIN_WR = 52.0
MIN_COMBO_SIZE = 3


def quintile_bounds(series: pd.Series) -> dict:
    s = series.dropna()
    q = s.quantile([0.2, 0.4, 0.6, 0.8]).values
    return {'q1_max': q[0], 'q2_min': q[0], 'q2_max': q[1], 'q3_min': q[1],
            'q3_max': q[2], 'q4_min': q[2], 'q4_max': q[3], 'q5_min': q[3]}


def build_bucket_masks(df: pd.DataFrame) -> dict:
    """Boolean column per candidate bucket. Boundaries come from TRAIN_YEARS only."""
    train = df[df['year'].isin(TRAIN_YEARS)]
    reg, inv = train[train['trade_direction'] == 'regular'], train[train['trade_direction'] == 'inverted']
    rb = {f: quintile_bounds(reg[f]) for f in ('daily_rsi', 'btc_change_during_pattern', 'stoch_at_d')}
    ib = {f: quintile_bounds(inv[f]) for f in ('daily_rsi', 'btc_change_during_pattern', 'stoch_at_d', 'dist_from_ma200')}

    is_reg, is_inv = df['trade_direction'] == 'regular', df['trade_direction'] == 'inverted'
    lng, sht = df['direction'] == 'LONG', df['direction'] == 'SHORT'
    dow, rsi = df['day_of_week'], df['daily_rsi']
    stoch, btc, ma = df['stoch_at_d'], df['btc_change_during_pattern'], df['dist_from_ma200']

    def between(x, b, q):
        return x.between(b[f'{q}_min'], b[f'{q}_max'])

    # NaN comparisons evaluate False, which matches the original notna() guards.
    return {
        'REGULAR_LONG_Monday':          is_reg & lng & (dow == 0),
        'REGULAR_LONG_BTCChange_Q1':    is_reg & lng & (btc <= rb['btc_change_during_pattern']['q1_max']),
        'REGULAR_LONG_Stoch_Q4':        is_reg & lng & between(stoch, rb['stoch_at_d'], 'q4'),
        'REGULAR_LONG_DailyRSI_Q5':     is_reg & lng & (rsi >= rb['daily_rsi']['q5_min']),
        'REGULAR_SHORT_Tuesday':        is_reg & sht & (dow == 1),
        'INVERTED_LONG_DailyRSI_Q5':    is_inv & lng & (rsi >= ib['daily_rsi']['q5_min']),
        'INVERTED_LONG_Thursday':       is_inv & lng & (dow == 4),
        'INVERTED_LONG_Stoch_Q2':       is_inv & lng & between(stoch, ib['stoch_at_d'], 'q2'),
        'INVERTED_SHORT_BTCChange_Q4':  is_inv & sht & (btc >= ib['btc_change_during_pattern']['q4_min']),
        'INVERTED_SHORT_Friday':        is_inv & sht & (dow == 5),
        'INVERTED_SHORT_DailyRSI_Q1':   is_inv & sht & (rsi <= ib['daily_rsi']['q1_max']),
        'INVERTED_SHORT_Stoch_Q2':      is_inv & sht & between(stoch, ib['stoch_at_d'], 'q2'),
        'INVERTED_SHORT_MA200_Q3':      is_inv & sht & between(ma, ib['dist_from_ma200'], 'q3'),
    }


def evaluate(mask: np.ndarray, is_win: np.ndarray, year: np.ndarray) -> dict:
    year_wr, year_n = {}, {}
    for y in SELECTION_YEARS:
        m = mask & (year == y)
        year_n[y] = int(m.sum())
        year_wr[y] = float(is_win[m].mean() * 100) if year_n[y] else 0.0
    wrs = [year_wr[y] for y in SELECTION_YEARS if year_n[y]]
    return {
        'passes': all(year_n[y] and year_wr[y] >= MIN_WR for y in SELECTION_YEARS),
        'total_trades': int(mask.sum()),
        'overall_wr': float(is_win[mask].mean() * 100) if mask.any() else 0.0,
        'year_wr': year_wr, 'year_n': year_n,
        'min_year_wr': min(wrs) if wrs else 0.0,
        'wr_std': float(np.std(wrs)) if wrs else 999.0,
    }


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument('trades_csv')
    ap.add_argument('--top', type=int, default=20)
    args = ap.parse_args()

    df = pd.read_csv(args.trades_csv)
    df['year'] = pd.to_datetime(df['entry_time']).dt.year
    buckets = build_bucket_masks(df)
    names = list(buckets)
    masks = {k: v.to_numpy() for k, v in buckets.items()}
    is_win, year = df['is_win'].astype(bool).to_numpy(), df['year'].to_numpy()

    valid = []
    for size in range(MIN_COMBO_SIZE, len(names) + 1):
        for combo in combinations(names, size):
            mask = np.logical_or.reduce([masks[b] for b in combo])
            r = evaluate(mask, is_win, year)
            if r['passes']:
                valid.append({'buckets': combo, 'size': size, **r})
        print(f"size {size:>2}: {sum(c['size'] == size for c in valid)} combinations pass")

    if not valid:
        print(f"\nNo combination holds >= {MIN_WR}% in every year of {SELECTION_YEARS}.")
        return

    valid.sort(key=lambda c: c['total_trades'], reverse=True)
    print(f"\n{len(valid)} combinations hold >= {MIN_WR}% WR in every year of {SELECTION_YEARS}.\n")
    hdr = ''.join(f'{y:>8}' for y in SELECTION_YEARS)
    print(f"{'rank':>4} {'size':>4} {'trades':>7} {'WR':>7} {'minWR':>7}{hdr}")
    for i, c in enumerate(valid[:args.top], 1):
        yrs = ''.join(f"{c['year_wr'][y]:>7.1f}%" for y in SELECTION_YEARS)
        print(f"{i:>4} {c['size']:>4} {c['total_trades']:>7,} {c['overall_wr']:>6.2f}% {c['min_year_wr']:>6.2f}%{yrs}")

    best = valid[0]
    print("\nRank #1 buckets:")
    for b in best['buckets']:
        print(f"  - {b}")


if __name__ == '__main__':
    main()
