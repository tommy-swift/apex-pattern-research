#!/usr/bin/env python3
"""
Backtest vs replay equivalence check.

The bot has two independent execution paths over the same strategy:

  backtest  vectorised-per-coin research engine. Fast, sees the whole dataset.
  replay    the live bot, unmodified, fed historical candles one 4h tick at a time
            through a global clock. Same code path as production: orchestrator,
            executor, allocation tracking, drop-stop.

If the two disagree, at least one of them is wrong, and the backtest numbers
mean nothing for live trading. This script matches trades across the two logs
on (coin, entry bar, direction) and reports where they diverge. Every mismatch
it surfaced was traced to a root cause. Three were real bugs, two of them
live-money risks (see docs/VALIDATION_LOG.md).

Usage
  python research/compare_engines.py BACKTEST_trades.csv REPLAY_trades.csv [--label 2023]
"""

import argparse

import numpy as np
import pandas as pd


def _load(path: str) -> pd.DataFrame:
    df = pd.read_csv(path)
    for col in ('entry_time', 'exit_time'):
        if pd.api.types.is_numeric_dtype(df[col]):          # replay logs epoch-ms
            df[col] = pd.to_datetime(df[col], unit='ms', utc=True)
        else:
            df[col] = pd.to_datetime(df[col], utc=True)
    df['key'] = (df['coin'].str.strip().str.upper().str.replace('/', '_') + '|'
                 + df['entry_time'].dt.floor('h').astype(str) + '|'
                 + df['direction'].str.strip().str.upper())
    df['win'] = df['exit_reason'].astype(str).str.contains('Take Profit')
    return df.sort_values('entry_time').reset_index(drop=True)


def _stats(df: pd.DataFrame) -> dict:
    gross_win = df.loc[df['pnl'] > 0, 'pnl'].sum()
    gross_loss = -df.loc[df['pnl'] < 0, 'pnl'].sum()
    return {'trades': len(df), 'win_rate': df['win'].mean() * 100,
            'profit_factor': gross_win / gross_loss if gross_loss else float('inf')}


def compare(bt_path: str, rp_path: str) -> dict:
    bt, rp = _load(bt_path), _load(rp_path)
    bk, rk = set(bt['key']), set(rp['key'])
    matched = bk & rk
    # One coin can open several trades on the same bar (different X points), so
    # count trades as a multiset, not unique keys.
    bc, rc = bt['key'].value_counts(), rp['key'].value_counts()
    both = bc.index.union(rc.index)
    bc, rc = bc.reindex(both, fill_value=0), rc.reindex(both, fill_value=0)
    n_matched = int(np.minimum(bc, rc).sum())

    b = bt.drop_duplicates('key').set_index('key').loc[sorted(matched)]
    r = rp.drop_duplicates('key').set_index('key').loc[sorted(matched)]
    same_exit = (b['exit_reason'].values == r['exit_reason'].values)
    pnl_pct_diff = np.abs(b['pnl_percent'].values - r['pnl_percent'].values)

    return {
        'backtest': _stats(bt), 'replay': _stats(rp),
        'matched': n_matched,
        'backtest_only': int((bc - rc).clip(lower=0).sum()),
        'replay_only': int((rc - bc).clip(lower=0).sum()),
        'overlap_pct': n_matched / max(len(bt), len(rp)) * 100,
        'exit_reason_agree_pct': same_exit.mean() * 100 if len(matched) else 0.0,
        'pnl_identical_pct': (pnl_pct_diff < 0.01).mean() * 100 if len(matched) else 0.0,
        'backtest_only_trades': bt[bt['key'].isin(bk - rk)],
        'replay_only_trades': rp[rp['key'].isin(rk - bk)],
    }


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument('backtest_csv')
    ap.add_argument('replay_csv')
    ap.add_argument('--label', default='')
    ap.add_argument('--show', type=int, default=10, help='unmatched trades to list per side')
    args = ap.parse_args()

    res = compare(args.backtest_csv, args.replay_csv)
    print(f"=== Backtest vs replay {args.label}".rstrip())
    for side in ('backtest', 'replay'):
        s = res[side]
        print(f"  {side:<8} {s['trades']:>5} trades  WR {s['win_rate']:5.2f}%  PF {s['profit_factor']:.2f}")
    print(f"  matched {res['matched']}  |  backtest-only {res['backtest_only']}  |  replay-only {res['replay_only']}"
          f"  |  overlap {res['overlap_pct']:.1f}%")
    print(f"  on matched trades: exit reason agrees {res['exit_reason_agree_pct']:.1f}%, "
          f"PnL% identical {res['pnl_identical_pct']:.1f}%")

    for side in ('backtest_only_trades', 'replay_only_trades'):
        t = res[side]
        if len(t) and args.show:
            print(f"\n  {side.replace('_', ' ')} (first {args.show}):")
            for _, row in t.head(args.show).iterrows():
                print(f"    {row['entry_time']:%Y-%m-%d %H:%M}  {row['coin']:<12} {row['direction']:<5} {row['exit_reason']}")


if __name__ == '__main__':
    main()
