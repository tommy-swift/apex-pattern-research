"""
Signal filters for the APEx pattern strategy.

A detected XABCD pattern becomes a trade candidate in two directions:
  * regular  - trade the reversal at D (the classic harmonic idea)
  * inverted - trade continuation through D (fade the reversal)
Each (trade_type, direction) pair has its own filter, because the two behave
differently and their feature distributions differ.

Two independent filters, combined with OR:
  * Bucket filter   - market-context features at entry (day of week, daily RSI,
                      14-period stochastic, BTC move over the pattern), cut into
                      quintiles. Only historically winning quintiles pass.
  * Geometry filter - the pattern's own leg ratios (AB/XA, BC/AB, CD/BC, CD/XA),
                      cut into terciles (L/M/H). Only stable winning shapes pass.
A trade passing both is "both" and gets double position size.

All boundaries below were fit on 2022-2024 and frozen. IMPORTANT: this filter
layer is what failed out-of-sample -- see the README's Results section. It's
included here as a record of the method, not as a recommendation.

Extracted from ``pivot_reversal_detector.py``. Feature calculation was a method
on the backtest engine; here it's a standalone function with identical logic.
"""

from typing import Optional

import pandas as pd

# ---------------------------------------------------------------------------
# Frozen training-set boundaries (2022-2024)
# ---------------------------------------------------------------------------
# Quintile cut points per feature. Separate tables for regular vs inverted
# trades because their feature distributions differ.

QUINTILE_BOUNDARIES_REGULAR = {
    'daily_rsi': {
        'q1_max': 34.81095002700121,
        'q2_min': 34.81095002700121,
        'q2_max': 44.73684210526317,
        'q3_min': 44.73684210526317,
        'q3_max': 52.85888841557743,
        'q4_min': 52.85888841557743,
        'q4_max': 61.37292570345709,
        'q5_min': 61.37292570345709,
    },
    'btc_change_during_pattern': {
        'q1_max': -3.889599370745307,
        'q2_min': -3.889599370745307,
        'q2_max': 0.2441695937448251,
        'q3_min': 0.2441695937448251,
        'q3_max': 3.535433719063868,
        'q4_min': 3.535433719063868,
        'q4_max': 8.997371560510226,
        'q5_min': 8.997371560510226,
    },
    'stoch_at_d': {
        'q1_max': 22.284633552119743,
        'q2_min': 22.284633552119743,
        'q2_max': 35.872489764086595,
        'q3_min': 35.872489764086595,
        'q3_max': 56.81818181818178,
        'q4_min': 56.81818181818178,
        'q4_max': 72.95597484276735,
        'q5_min': 72.95597484276735,
    },
    'dist_from_ma200': {
        'q1_max': -12.399636393950342,
        'q2_min': -12.399636393950342,
        'q2_max': -4.954266604510334,
        'q3_min': -4.954266604510334,
        'q3_max': 1.3054214496975907,
        'q4_min': 1.3054214496975907,
        'q4_max': 8.645345976664576,
        'q5_min': 8.645345976664576,
    },
}

QUINTILE_BOUNDARIES_INVERTED = {
    'daily_rsi': {
        'q1_max': 35.02299528044463,
        'q2_min': 35.02299528044463,
        'q2_max': 44.67297722389568,
        'q3_min': 44.67297722389568,
        'q3_max': 52.90586664028493,
        'q4_min': 52.90586664028493,
        'q4_max': 61.28044861877402,
        'q5_min': 61.28044861877402,
    },
    'btc_change_during_pattern': {
        'q1_max': -3.9239678196062755,
        'q2_min': -3.9239678196062755,
        'q2_max': 0.2611582549615368,
        'q3_min': 0.2611582549615368,
        'q3_max': 3.582823991427038,
        'q4_min': 3.582823991427038,
        'q4_max': 8.942575620849901,
        'q5_min': 8.942575620849901,
    },
    'stoch_at_d': {
        'q1_max': 23.067142568523135,
        'q2_min': 23.067142568523135,
        'q2_max': 35.68192340947763,
        'q3_min': 35.68192340947763,
        'q3_max': 55.70299889559083,
        'q4_min': 55.70299889559083,
        'q4_max': 71.68784727952907,
        'q5_min': 71.68784727952907,
    },
    'dist_from_ma200': {
        'q1_max': -12.313177647779563,
        'q2_min': -12.313177647779563,
        'q2_max': -4.92587725165286,
        'q3_min': -4.92587725165286,
        'q3_max': 1.3213017479293838,
        'q4_min': 1.3213017479293838,
        'q4_max': 8.690349954240416,
        'q5_min': 8.690349954240416,
    },
}

# Leg-ratio tercile cut points: value <= t[0] -> 'L', <= t[1] -> 'M', else 'H'.
GEOMETRY_TERCILE_BOUNDARIES = {
    'regular_LONG': {
        'ab_xa_ratio': (0.5412196324, 0.8433421769),
        'bc_ab_ratio': (0.7763761591, 1.3087542217),
        'cd_bc_ratio': (0.7006766211, 1.1685129141),
        'cd_xa_ratio': (0.5465686303, 0.8511014900),
    },
    'regular_SHORT': {
        'ab_xa_ratio': (0.7248076785, 1.1249163881),
        'bc_ab_ratio': (0.5676359615, 0.9233575787),
        'cd_bc_ratio': (0.9108677634, 1.4772169261),
        'cd_xa_ratio': (0.6716544753, 1.0741046253),
    },
    'inverted_LONG': {
        'ab_xa_ratio': (0.7268878657, 1.1256316599),
        'bc_ab_ratio': (0.5677500899, 0.9346652377),
        'cd_bc_ratio': (0.9211641192, 1.4835592956),
        'cd_xa_ratio': (0.6870308954, 1.0809644772),
    },
    'inverted_SHORT': {
        'ab_xa_ratio': (0.5387624824, 0.8426106437),
        'bc_ab_ratio': (0.7759795735, 1.3127541253),
        'cd_bc_ratio': (0.7115886824, 1.1827290555),
        'cd_xa_ratio': (0.5502757987, 0.8530058668),
    },
}

# 7 stable geometry combinations that pass filter
GEOMETRY_WINNING_COMBINATIONS = {
    'regular_LONG': [('L', 'L', 'H', 'L'), ('H', 'M', 'H', 'H')],
    'regular_SHORT': [('H', 'L', 'H', 'H'), ('M', 'L', 'H', 'L')],
    'inverted_LONG': [('M', 'H', 'L', 'H')],
    'inverted_SHORT': [('M', 'H', 'L', 'M'), ('H', 'M', 'M', 'H')],
}


FEATURE_MIN_HISTORY_BARS = 200   # skip patterns without enough history for features
FEATURE_LOOKBACK_BARS = 500      # bounded window (~83 days of 4h bars) -> constant cost


# ---------------------------------------------------------------------------
# Indicators
# ---------------------------------------------------------------------------

def calculate_rsi(prices, period=14):
    """Calculate RSI indicator"""
    delta = prices.diff()
    gain = (delta.where(delta > 0, 0)).rolling(window=period).mean()
    loss = (-delta.where(delta < 0, 0)).rolling(window=period).mean()
    rs = gain / loss
    rsi = 100 - (100 / (1 + rs))
    return rsi

def calculate_stochastic(high, low, close, period=14):
    """Calculate Stochastic Oscillator"""
    lowest_low = low.rolling(window=period).min()
    highest_high = high.rolling(window=period).max()
    stoch = 100 * (close - lowest_low) / (highest_high - lowest_low)
    return stoch

def calculate_sma(prices, period):
    """Calculate Simple Moving Average"""
    return prices.rolling(window=period).mean()

def resample_to_daily(df_4h):
    """Convert 4H candles to daily candles"""
    daily = df_4h.resample('1D').agg({
        'open': 'first',
        'high': 'max',
        'low': 'min',
        'close': 'last',
        'volume': 'sum'
    })
    return daily.dropna()


# ---------------------------------------------------------------------------
# Feature extraction (point-in-time: uses only bars up to and including entry)
# ---------------------------------------------------------------------------

def compute_entry_features(pattern, df: pd.DataFrame, entry_bar_idx: int,
                           btc_df: Optional[pd.DataFrame] = None) -> dict:
    """
    Market-context features at the trade's entry bar.

    Every indicator is computed on a window ending at ``entry_bar_idx`` -- an
    earlier version computed RSI on the full history and cached it, which quietly
    leaked future candles into the filter. Returns {} when there's not enough
    history, which makes the bucket filter reject the trade.

    Args:
        pattern:       a completed ``Pattern`` (only X's bar index is used here)
        df:            4h OHLCV with a DatetimeIndex
        entry_bar_idx: positional index of the entry candle in ``df``
        btc_df:        BTC 4h OHLCV with a DatetimeIndex (optional)
    """
    if entry_bar_idx < FEATURE_MIN_HISTORY_BARS:
        return {}
    if not isinstance(df.index, pd.DatetimeIndex):
        return {}

    features = {}
    entry_time = df.index[entry_bar_idx]
    x_time = df.index[pattern.x.index]
    window = df.iloc[max(0, entry_bar_idx - FEATURE_LOOKBACK_BARS):entry_bar_idx + 1]

    features['day_of_week'] = int(entry_time.weekday())

    try:
        daily_df = resample_to_daily(window)
        if len(daily_df) > 50:
            daily_idx = daily_df.index.get_indexer([entry_time], method='ffill')[0]
            if 50 <= daily_idx < len(daily_df):
                daily_rsi = calculate_rsi(daily_df.iloc[:daily_idx + 1]['close'], 14)
                if len(daily_rsi) > 0 and pd.notna(daily_rsi.iloc[-1]):
                    features['daily_rsi'] = daily_rsi.iloc[-1]
    except Exception:
        pass  # feature simply absent -> buckets that need it can't fire

    try:
        stoch = calculate_stochastic(window['high'], window['low'], window['close'], period=14)
        if len(stoch) > 0 and pd.notna(stoch.iloc[-1]):
            features['stoch_at_d'] = stoch.iloc[-1]
    except Exception:
        pass

    if btc_df is not None:
        try:
            x_idx = btc_df.index.get_indexer([x_time], method='nearest')[0]
            e_idx = btc_df.index.get_indexer([entry_time], method='nearest')[0]
            if 0 <= x_idx < len(btc_df) and 0 <= e_idx < len(btc_df):
                btc_x = btc_df.iloc[x_idx]['close']
                if btc_x > 0:
                    features['btc_change_during_pattern'] = (btc_df.iloc[e_idx]['close'] / btc_x - 1) * 100
        except Exception:
            pass

    return features


# ---------------------------------------------------------------------------
# Filters
# ---------------------------------------------------------------------------

def check_bucket_filter(trade_type, direction, features):
    """
    Check if trade passes winning bucket criteria

    Args:
        trade_type: 'regular' or 'inverted'
        direction: 'LONG' or 'SHORT'
        features: dict with calculated features

    Returns:
        (passes: bool, reason: str or None)
    """
    # Use separate boundaries for regular vs inverted (they have different distributions!)
    if trade_type == 'regular':
        bounds_rsi = QUINTILE_BOUNDARIES_REGULAR['daily_rsi']
        bounds_btc = QUINTILE_BOUNDARIES_REGULAR['btc_change_during_pattern']
        bounds_stoch = QUINTILE_BOUNDARIES_REGULAR['stoch_at_d']
    else:  # inverted
        bounds_rsi = QUINTILE_BOUNDARIES_INVERTED['daily_rsi']
        bounds_btc = QUINTILE_BOUNDARIES_INVERTED['btc_change_during_pattern']
        bounds_stoch = QUINTILE_BOUNDARIES_INVERTED['stoch_at_d']

    # REGULAR LONG (4 buckets)
    if trade_type == 'regular' and direction == 'LONG':
        # Monday
        if features.get('day_of_week') is not None and features['day_of_week'] == 0:
            return (True, 'REGULAR_LONG_Monday')

        # BTC Change Q1 (most negative)
        if features.get('btc_change_during_pattern') is not None and features['btc_change_during_pattern'] <= bounds_btc['q1_max']:
            return (True, 'REGULAR_LONG_BTCChange_Q1')

        # Stochastic Q4
        if (features.get('stoch_at_d') is not None and
            bounds_stoch['q4_min'] <= features['stoch_at_d'] <= bounds_stoch['q4_max']):
            return (True, 'REGULAR_LONG_Stoch_Q4')

        # Daily RSI Q5 (highest quintile)
        if features.get('daily_rsi') is not None and features['daily_rsi'] >= bounds_rsi['q5_min']:
            return (True, 'REGULAR_LONG_DailyRSI_Q5')

    # REGULAR SHORT winning buckets (1 bucket)
    elif trade_type == 'regular' and direction == 'SHORT':
        # Tuesday
        if features.get('day_of_week') is not None and features['day_of_week'] == 1:
            return (True, 'REGULAR_SHORT_Tuesday')

    # INVERTED LONG (2 buckets)
    elif trade_type == 'inverted' and direction == 'LONG':
        # Thursday
        if features.get('day_of_week') is not None and features['day_of_week'] == 4:
            return (True, 'INVERTED_LONG_Thursday')

        # Stochastic Q2 (second quintile)
        if (features.get('stoch_at_d') is not None and
            bounds_stoch['q2_min'] <= features['stoch_at_d'] <= bounds_stoch['q2_max']):
            return (True, 'INVERTED_LONG_Stoch_Q2')

    # INVERTED SHORT winning buckets (0 buckets)
    elif trade_type == 'inverted' and direction == 'SHORT':
        pass

    return (False, None)


def check_geometry_filter(trade_type, direction, pattern):
    """
    Check if trade passes geometry filter based on leg ratio combinations.

    Args:
        trade_type: 'regular' or 'inverted'
        direction: 'LONG' or 'SHORT'
        pattern: Pattern object with XABCD pivot points

    Returns:
        (passes: bool, geometry_tuple: tuple or None)
    """
    # Calculate leg distances (percentage moves)
    x_price = pattern.x.price
    a_price = pattern.a.price
    b_price = pattern.b.price
    c_price = pattern.c.price
    d_price = pattern.d.price

    xa_dist = abs(a_price - x_price) / x_price * 100
    ab_dist = abs(b_price - a_price) / a_price * 100
    bc_dist = abs(c_price - b_price) / b_price * 100
    cd_dist = abs(d_price - c_price) / c_price * 100

    # Calculate ratios (handle division by zero)
    if xa_dist <= 0 or ab_dist <= 0 or bc_dist <= 0:
        return (False, None)

    ab_xa_ratio = ab_dist / xa_dist
    bc_ab_ratio = bc_dist / ab_dist
    cd_bc_ratio = cd_dist / bc_dist
    cd_xa_ratio = cd_dist / xa_dist

    # Get boundaries for this trade_type/direction
    key = f'{trade_type}_{direction}'
    if key not in GEOMETRY_TERCILE_BOUNDARIES:
        return (False, None)

    bounds = GEOMETRY_TERCILE_BOUNDARIES[key]

    # Assign L/M/H buckets for each ratio
    def get_bucket(value, bound_tuple):
        """Assign L/M/H bucket based on tercile boundaries"""
        if value <= bound_tuple[0]:
            return 'L'
        elif value <= bound_tuple[1]:
            return 'M'
        else:
            return 'H'

    ab_bucket = get_bucket(ab_xa_ratio, bounds['ab_xa_ratio'])
    bc_bucket = get_bucket(bc_ab_ratio, bounds['bc_ab_ratio'])
    cd_bucket = get_bucket(cd_bc_ratio, bounds['cd_bc_ratio'])
    cdxa_bucket = get_bucket(cd_xa_ratio, bounds['cd_xa_ratio'])

    geometry_tuple = (ab_bucket, bc_bucket, cd_bucket, cdxa_bucket)

    # Check if this geometry is in the winning combinations
    if key in GEOMETRY_WINNING_COMBINATIONS:
        if geometry_tuple in GEOMETRY_WINNING_COMBINATIONS[key]:
            return (True, geometry_tuple)

    return (False, geometry_tuple)


def check_combined_filter(trade_type, direction, features, pattern):
    """
    Check if trade passes EITHER bucket filter OR geometry filter.

    Returns:
        (passes: bool, filter_source: str or None, reason: str or None)
        filter_source is 'bucket', 'geometry', or 'both' if trade passes
    """
    bucket_passes, bucket_reason = check_bucket_filter(trade_type, direction, features)
    geometry_passes, geometry_tuple = check_geometry_filter(trade_type, direction, pattern)

    if bucket_passes and geometry_passes:
        return (True, 'both', f'{bucket_reason}+GEOM{geometry_tuple}')
    elif bucket_passes:
        return (True, 'bucket', bucket_reason)
    elif geometry_passes:
        return (True, 'geometry', f'GEOM_{trade_type}_{direction}_{geometry_tuple}')
    else:
        return (False, None, None)


