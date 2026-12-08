#!/usr/bin/env python3
"""
Scan a 4h OHLCV CSV for XABCD patterns and show how the filters would score each one.

    python examples/scan_csv.py path/to/SOL_USD_4H.csv [--btc path/to/BTC_USD_4H.csv]
    python examples/scan_csv.py --demo          # synthetic data, no download needed

CSV columns: timestamp, open, high, low, close[, volume]
"""

import argparse
import os
import sys

import pandas as pd

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), '..'))
from apex.filters import check_combined_filter, compute_entry_features  # noqa: E402
from apex.pattern_scanner import PatternScanner                         # noqa: E402


def load(path):
    df = pd.read_csv(path)
    df['timestamp'] = pd.to_datetime(df['timestamp'])
    return df.set_index('timestamp').sort_index()


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('csv', nargs='?')
    ap.add_argument('--btc')
    ap.add_argument('--demo', action='store_true')
    args = ap.parse_args()

    if args.demo:
        sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), '..', 'tests'))
        from test_core import synthetic_candles
        df, btc = synthetic_candles(n=900), None
    elif args.csv:
        df, btc = load(args.csv), (load(args.btc) if args.btc else None)
    else:
        ap.error('give a CSV path or --demo')

    patterns = PatternScanner().find_patterns(df)
    print(f"{len(df)} candles -> {len(patterns)} completed XABCD patterns\n")
    print(f"{'D time':<17} {'D':>5} {'XA%':>6} {'CD%':>6}  regular        inverted")
    for p in patterns:
        # Entry is 2 or 5 bars after D, matching the D-confirmation lag.
        entry = p.d.index + (5 if p.a.index - p.x.index >= 20 else 2)
        if entry >= len(df):
            continue
        feats = compute_entry_features(p, df, entry, btc)
        reversal = 'LONG' if p.is_bullish() else 'SHORT'
        continuation = 'SHORT' if reversal == 'LONG' else 'LONG'
        reg = check_combined_filter('regular', reversal, feats, p)
        inv = check_combined_filter('inverted', continuation, feats, p)
        fmt = lambda d, r: f"{d:<5} {(r[1] or '-'):<8}"
        print(f"{p.d.time:%Y-%m-%d %H:%M} {'low' if p.is_bullish() else 'high':>5} "
              f"{p.xa_distance_pct*100:6.1f} {p.cd_distance_pct*100:6.1f}  "
              f"{fmt(reversal, reg)} {fmt(continuation, inv)}")


if __name__ == '__main__':
    main()
