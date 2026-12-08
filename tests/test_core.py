"""
Run with:  python -m pytest tests/        (or just: python tests/test_core.py)

Uses synthetic price data, so no market data is needed to run them.
"""

import os
import sys
from datetime import datetime, timedelta

import numpy as np
import pandas as pd

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), '..'))
from apex.drop_stop import area_balanced_slope          # noqa: E402
from apex.filters import check_geometry_filter          # noqa: E402
from apex.pattern_scanner import PatternScanner         # noqa: E402


def synthetic_candles(n=700, seed=7, vol=0.03):
    """Random-walk 4h candles, volatile enough to form 10%+ swings."""
    rng = np.random.default_rng(seed)
    close = 100 * np.exp(np.cumsum(rng.normal(0, vol, n)))
    open_ = np.r_[close[0], close[:-1]]
    wick = np.abs(rng.normal(0, vol / 2, n))
    df = pd.DataFrame({
        'open': open_, 'close': close,
        'high': np.maximum(open_, close) * (1 + wick),
        'low': np.minimum(open_, close) * (1 - wick),
        'volume': 1.0,
    }, index=pd.date_range('2023-01-01', periods=n, freq='4h'))
    return df


def _key(p):
    return tuple((q.index, q.price, q.is_high) for q in (p.x, p.a, p.b, p.c, p.d))


def test_scanner_finds_patterns():
    pats = PatternScanner().find_patterns(synthetic_candles())
    assert len(pats) > 0
    for p in pats:
        assert p.x.index < p.a.index < p.b.index < p.c.index < p.d.index
        # pivots alternate high/low
        assert p.x.is_high != p.a.is_high != p.b.is_high != p.c.is_high != p.d.is_high


def test_scanner_is_causal():
    """
    The live bot sees one candle at a time. Feed the scanner a frame that grows
    by one bar per step, so it physically cannot read the future, and check it
    produces exactly what a batch pass over the full history produces. If the
    batch path peeked ahead anywhere, the two would differ.
    """
    df = synthetic_candles(n=500, seed=11)
    batch = [_key(p) for p in PatternScanner().find_patterns(df)]

    scanner, live = PatternScanner(), []
    for i in range(len(df)):
        live += [_key(p) for p in scanner.process_incremental(df.iloc[:i + 1])]

    assert batch and batch == live


def test_slope_recovers_linear_trend():
    t0 = datetime(2024, 1, 1)
    # equity growing by exactly 1% of the starting value per day
    hist = [(t0 + timedelta(days=d), 10_000 * (1 + 0.01 * d)) for d in range(22)]
    slope = area_balanced_slope(hist, hist[0][0], hist[-1][0])
    assert abs(slope - 1.0) < 1e-3


def test_slope_ignores_single_late_spike_direction():
    """A steady decline with one late bounce still reads as declining."""
    t0 = datetime(2024, 1, 1)
    hist = [(t0 + timedelta(days=d), 10_000 * (1 - 0.02 * d)) for d in range(21)]
    hist[-1] = (hist[-1][0], 10_000)  # snaps back to the start value on the last day
    assert area_balanced_slope(hist, hist[0][0], hist[-1][0]) < 0


def test_geometry_filter_returns_tercile_tuple():
    pats = PatternScanner().find_patterns(synthetic_candles())
    passes, geom = check_geometry_filter('regular', 'LONG', pats[0])
    assert isinstance(passes, bool)
    assert geom is None or (len(geom) == 4 and set(geom) <= {'L', 'M', 'H'})


if __name__ == '__main__':
    for name, fn in list(globals().items()):
        if name.startswith('test_'):
            fn()
            print(f'ok  {name}')
