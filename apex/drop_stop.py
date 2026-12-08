"""
Drop-stop: an equity-curve circuit breaker.

Instead of a hard max-drawdown, the bot measures the *trend* of its own equity:

  Trigger: once >= TRIGGER_DAYS have passed since the last equity peak, fit the
           area-balanced line from the peak to now. If its slope is
           <= TRIGGER_SLOPE (%/day), stop opening real trades.
  Pause:   keep "trading" on paper. Virtual trades are sized from a virtual
           equity balance, with the same 80% allocation cap as real trades.
  Resume:  once >= RESUME_DAYS have passed since the virtual equity low, fit the
           same line from the low. If the slope is >= RESUME_SLOPE, trade for real again.

Why area-balanced and not peak-to-now or least squares? A single sharp loss
right before the check dominates a peak-to-now return, and least squares is
pulled around by a few outliers. The area-balanced line starts at the window's
first equity value and picks the end value that makes the area above the line
equal the area below it. It asks "on average, which way has this equity curve
been heading?", which is the question that matters.

Known limitation, found out-of-sample: the trigger catches crashes but not slow
bleeds. A -0.5%/day decline over 8 months never crosses -1.5%/day over 21 days.
That's documented in the README rather than tuned away.

Extracted from ``pivot_reversal_detector.py`` / ``optimize_drop_stop_v2.py``.
"""

from datetime import datetime
from typing import List, Optional, Tuple

TRIGGER_DAYS = 21
TRIGGER_SLOPE = -1.5   # %/day
RESUME_DAYS = 14
RESUME_SLOPE = 0.3     # %/day


def area_balanced_slope(capital_history: List[Tuple[datetime, float]],
                        start_time: datetime, end_time: datetime) -> Optional[float]:
    """
    Slope (in % of starting equity per day) of the area-balanced line through
    ``capital_history`` between ``start_time`` and ``end_time``.

    Equity is treated as piecewise linear between recorded points. The line is
    anchored at the first point in the window, and its end value is found by
    bisection so that the signed area between equity and line is ~0.

    Returns None if the window has fewer than two points or no duration.
    """
    window = [(ts, cap) for ts, cap in capital_history if start_time <= ts <= end_time]
    if len(window) < 2:
        return None

    start_capital = window[0][1]
    if start_capital <= 0:
        return None

    total_days = (end_time - start_time).total_seconds() / 86400
    if total_days <= 0:
        return None

    # Precompute each segment's offsets once; the bisection reuses them.
    segments = []
    for (t1, c1), (t2, c2) in zip(window, window[1:]):
        segments.append((
            (t1 - start_time).total_seconds() / 86400,
            (t2 - start_time).total_seconds() / 86400,
            c1, c2,
        ))

    def signed_area(end_value: float) -> float:
        rise = end_value - start_capital
        area = 0.0
        for o1, o2, c1, c2 in segments:
            line1 = start_capital + rise * (o1 / total_days)
            line2 = start_capital + rise * (o2 / total_days)
            area += 0.5 * (o2 - o1) * ((c1 - line1) + (c2 - line2))   # trapezoid
        return area

    # Area is monotonically decreasing in end_value, so bisect.
    low, high = 0.0, start_capital * 3
    mid = (low + high) / 2
    for _ in range(50):
        mid = (low + high) / 2
        area = signed_area(mid)
        if abs(area) < 0.01:
            break
        if area > 0:
            low = mid
        else:
            high = mid

    pct_change = (mid - start_capital) / start_capital * 100
    return pct_change / total_days
