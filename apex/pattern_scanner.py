"""
XABCD swing-pattern scanner.

Extracted from the APEx trading bot (``pivot_reversal_detector.py``), where this
exact class drives both the historical backtest and the live/replay engine. The
cleanup for this repo removed dead helper methods and unused state, named the
magic numbers, and documented the algorithm. Detection logic is unchanged and was
verified pattern-for-pattern against the production module (see README).

Terminology
-----------
Pivot      A swing high (low) whose high (low) is strictly greater (less) than the
           5 bars on each side.
XABCD      Five alternating pivots. X->A is the impulse leg (>= 10%), A->B and B->C
           are the retracement legs, C->D is the final leg into the reversal point D.
Causality  The scanner never reads a candle after the one it is processing.
"""

import math
from dataclasses import dataclass
from typing import List

import pandas as pd

MIN_XA_DISTANCE_PCT = 0.10       # impulse leg must be at least 10%
MIN_CD_DISTANCE_PCT = 0.04       # final leg must be at least 4%
MIN_CD_TO_LONGEST_LEG = 0.65     # CD must last ~65% as long as the longest prior leg
MAX_REANCHORS = 20               # cap on A/B/C re-anchoring attempts per candle
PIVOT_CONFIRMATION_BARS = 5

DEFAULT_CONFIG = {'PIVOT_CONFIRMATION_BARS': PIVOT_CONFIRMATION_BARS}


@dataclass
class Pivot:
    """A confirmed swing high or swing low on the candle series."""
    index: int
    time: pd.Timestamp
    price: float
    is_high: bool
    label: str

@dataclass
class Pattern:
    """A completed five-point XABCD structure. D is the reversal point where a trade is considered."""
    x: Pivot
    a: Pivot
    b: Pivot
    c: Pivot
    d: Pivot
    xa_distance_pct: float
    ab_distance_pct: float
    bc_distance_pct: float
    cd_distance_pct: float
    pattern_id: str

    def is_bullish(self) -> bool:
        """Bullish if D is a low (reversal upward)"""
        return not self.d.is_high

class PatternScanner:
    """
    Sequential, causal XABCD pattern scanner.

    Every candle is processed exactly once, in order, and each step reads only
    candles at or before ``current_idx``. That makes ``find_patterns`` (batch over
    a full history) and ``process_incremental`` (one new candle at a time, as in
    live trading) produce identical results -- see ``tests/test_core.py``.

    State machine per candidate pattern:
        looking_for_A -> looking_for_B -> looking_for_C -> looking_for_D -> completed
    Any stage can be invalidated when price breaks an earlier pivot. Stages B, C
    and D can also *re-anchor* the previous pivot (A, B or C) when price extends
    past it before a valid next leg forms -- this is what keeps the scanner from
    locking onto a stale swing point.
    """

    def __init__(self, config: dict = None):
        self.config = config or DEFAULT_CONFIG
        self.patterns_in_progress = []
        self.completed_patterns = []
        self.confirmed_pivots = []
        self.potential_pivots = []

    def find_patterns(self, df: pd.DataFrame) -> List[Pattern]:
        """Find all valid patterns - scan sequentially without lookahead"""
        self.completed_patterns = []
        self.patterns_in_progress = []
        self.confirmed_pivots = []
        self.potential_pivots = []

        min_bars_needed = self.config['PIVOT_CONFIRMATION_BARS'] * 2 + 1
        if len(df) < min_bars_needed:
            return []

        # Process each candle sequentially
        for current_idx in range(len(df)):
            self._process_candle_sequential(df, current_idx)

        return self.completed_patterns

    def process_incremental(self, df: pd.DataFrame, new_candle_idx: int = None) -> List[Pattern]:
        """
        Process only the new candle incrementally WITHOUT resetting state.

        This is much faster than find_patterns() because it:
        1. Keeps existing pattern candidates in memory
        2. Only processes the new candle
        3. Returns only NEW completed patterns

        Args:
            df: Full DataFrame with the new candle appended
            new_candle_idx: Index of the new candle (default: last candle)

        Returns:
            List of newly completed patterns (not previously returned)
        """
        if new_candle_idx is None:
            new_candle_idx = len(df) - 1

        min_bars_needed = self.config['PIVOT_CONFIRMATION_BARS'] * 2 + 1
        if len(df) < min_bars_needed:
            return []

        # Track how many patterns were completed before this candle
        patterns_before = len(self.completed_patterns)

        # Process just the new candle (state is preserved from previous calls)
        self._process_candle_sequential(df, new_candle_idx)

        # Return only the NEW patterns completed by this candle
        new_patterns = self.completed_patterns[patterns_before:]
        return new_patterns

    def reset_state(self):
        """Explicitly reset scanner state (use when switching coins or resetting)"""
        self.completed_patterns = []
        self.patterns_in_progress = []
        self.confirmed_pivots = []
        self.potential_pivots = []

    def adjust_indices_after_trim(self, num_removed: int):
        """
        Shift all stored bar indices after the oldest ``num_removed`` candles are
        dropped from a rolling live window, so scanning continues without a reset.
        Pivots that fall off the front are discarded, and so is any in-progress
        pattern whose X/A/B/C would.
        """
        def shifted(p: Pivot) -> Pivot:
            return Pivot(p.index - num_removed, p.time, p.price, p.is_high, p.label)

        self.confirmed_pivots = [shifted(p) for p in self.confirmed_pivots
                                 if p.index - num_removed >= 0]
        self.potential_pivots = [{**p, 'index': p['index'] - num_removed}
                                 for p in self.potential_pivots
                                 if p['index'] - num_removed >= 0]

        kept = []
        for state in self.patterns_in_progress:
            valid = True
            for key in ('X', 'A', 'B', 'C'):
                if valid and state.get(key) is not None:
                    if state[key].index - num_removed < 0:
                        valid = False
                    else:
                        state[key] = shifted(state[key])
            if valid and state.get('potential_A') is not None:
                pa = state['potential_A']
                state['potential_A'] = shifted(pa) if pa.index - num_removed >= 0 else None
            if valid:
                kept.append(state)
        self.patterns_in_progress = kept

    def get_state_summary(self) -> dict:
        """Get summary of current scanner state (for debugging/monitoring)"""
        return {
            'patterns_in_progress': len(self.patterns_in_progress),
            'confirmed_pivots': len(self.confirmed_pivots),
            'potential_pivots': len(self.potential_pivots),
            'completed_patterns': len(self.completed_patterns),
            'stages': {
                'looking_for_A': sum(1 for p in self.patterns_in_progress if p.get('stage') == 'looking_for_A'),
                'looking_for_B': sum(1 for p in self.patterns_in_progress if p.get('stage') == 'looking_for_B'),
                'looking_for_C': sum(1 for p in self.patterns_in_progress if p.get('stage') == 'looking_for_C'),
                'looking_for_D': sum(1 for p in self.patterns_in_progress if p.get('stage') == 'looking_for_D'),
            }
        }

    def _process_candle_sequential(self, df: pd.DataFrame, current_idx: int):
        """
        Advance the scanner by one candle.

        1. Register swing-point candidates among the last 5 bars (5 lower highs /
           higher lows before them).
        2. Promote candidates to confirmed pivots once 5 bars after them respect
           the extreme; drop candidates that never confirm.
        3. Seed new patterns with each fresh pivot as X, at both 5-bar and 15-bar
           confirmation strengths.
        4. Step every in-progress pattern through its state machine.
        """
        # First, check if current candle could be a potential pivot
        # Look back 5 bars to see if any could be pivot candidates
        if current_idx >= 5:
            for back_idx in range(max(0, current_idx - 5), current_idx + 1):
                if back_idx < 5:
                    continue  # Need at least 5 bars before

                # Check if this could be a potential pivot (5 bars before it)
                is_potential_high = True
                is_potential_low = True
                current_high = df.iloc[back_idx]['high']
                current_low = df.iloc[back_idx]['low']

                # Check 5 bars before
                for j in range(1, 6):
                    if back_idx - j >= 0:
                        if df.iloc[back_idx - j]['high'] >= current_high:
                            is_potential_high = False
                        if df.iloc[back_idx - j]['low'] <= current_low:
                            is_potential_low = False

                # If it's a potential pivot and not already tracked
                if (is_potential_high or is_potential_low) and back_idx not in [p['index'] for p in self.potential_pivots]:
                    if is_potential_high:
                        self.potential_pivots.append({
                            'index': back_idx,
                            'time': df.index[back_idx],
                            'price': current_high,
                            'is_high': True,
                            'bars_after': current_idx - back_idx,
                            'confirmation_needed': 5
                        })
                    if is_potential_low:
                        self.potential_pivots.append({
                            'index': back_idx,
                            'time': df.index[back_idx],
                            'price': current_low,
                            'is_high': False,
                            'bars_after': current_idx - back_idx,
                            'confirmation_needed': 5
                        })

        # Update bars_after for all potential pivots
        for pot_pivot in self.potential_pivots:
            pot_pivot['bars_after'] = current_idx - pot_pivot['index']

        # Check if any potential pivots can now be confirmed
        newly_confirmed = []
        for pot_pivot in self.potential_pivots[:]:
            if pot_pivot['bars_after'] >= pot_pivot['confirmation_needed']:
                # Check if all bars after this pivot respect it
                confirmed = True
                for j in range(1, pot_pivot['confirmation_needed'] + 1):
                    check_idx = pot_pivot['index'] + j
                    if check_idx <= current_idx:
                        if pot_pivot['is_high']:
                            if df.iloc[check_idx]['high'] >= pot_pivot['price']:
                                confirmed = False
                                break
                        else:
                            if df.iloc[check_idx]['low'] <= pot_pivot['price']:
                                confirmed = False
                                break

                if confirmed:
                    # Create confirmed pivot
                    pivot = Pivot(
                        index=pot_pivot['index'],
                        time=pot_pivot['time'],
                        price=pot_pivot['price'],
                        is_high=pot_pivot['is_high'],
                        label=""
                    )
                    newly_confirmed.append(pivot)
                    self.confirmed_pivots.append(pivot)
                    self.potential_pivots.remove(pot_pivot)
                elif pot_pivot['bars_after'] > pot_pivot['confirmation_needed'] + 5:
                    # If we're well past confirmation and it's still not confirmed, remove it
                    self.potential_pivots.remove(pot_pivot)

        # Start new patterns from newly confirmed pivots
        for pivot in newly_confirmed:
            # Start patterns with this pivot as X
            for conf_bars in [5, 15]:
                if pivot.index >= conf_bars and current_idx - pivot.index >= conf_bars:
                    # Check if pivot actually has the required confirmation
                    has_conf = True
                    for j in range(1, conf_bars + 1):
                        if pivot.index - j >= 0:
                            if pivot.is_high:
                                if df.iloc[pivot.index - j]['high'] >= pivot.price:
                                    has_conf = False
                                    break
                            else:
                                if df.iloc[pivot.index - j]['low'] <= pivot.price:
                                    has_conf = False
                                    break
                        if pivot.index + j < len(df) and pivot.index + j <= current_idx:
                            if pivot.is_high:
                                if df.iloc[pivot.index + j]['high'] >= pivot.price:
                                    has_conf = False
                                    break
                            else:
                                if df.iloc[pivot.index + j]['low'] <= pivot.price:
                                    has_conf = False
                                    break

                    if has_conf:
                        # Check if pattern already exists
                        # Use timestamp instead of index so pattern_id doesn't change when data is trimmed
                        pattern_id = f"pattern_{pivot.time}_{conf_bars}bar"
                        already_exists = any(
                            state.get('pattern_id') == pattern_id
                            for state in self.patterns_in_progress
                        )

                        if not already_exists:
                            new_pattern_state = {
                                'X': pivot,
                                'stage': 'looking_for_A',
                                'potential_A': None,
                                'pattern_id': pattern_id,
                                'x_confirmation': conf_bars
                            }
                            self.patterns_in_progress.append(new_pattern_state)

        # Process all patterns in progress
        patterns_to_remove = []
        for state in self.patterns_in_progress:
            if state['stage'] == 'looking_for_A':
                self._look_for_a_sequential(df, current_idx, state)
            elif state['stage'] == 'looking_for_B':
                self._look_for_b_sequential(df, current_idx, state)
            elif state['stage'] == 'looking_for_C':
                self._look_for_c_sequential(df, current_idx, state)
            elif state['stage'] == 'looking_for_D':
                self._look_for_d_sequential(df, current_idx, state)

            # Mark completed or invalid patterns for removal
            if state.get('completed') or state.get('invalid'):
                patterns_to_remove.append(state)

        # Remove completed/invalid patterns
        for state in patterns_to_remove:
            self.patterns_in_progress.remove(state)

    def _look_for_a_sequential(self, df: pd.DataFrame, current_idx: int, state: dict):
        """
        A = the earliest opposite-side confirmed pivot at least MIN_XA_DISTANCE_PCT
        away from X. The pattern is invalid if price breaks X before A forms.
        """
        x = state['X']
        state['found_b_candidate'] = False

        # Check if price has EVER exceeded X's extreme since X was found
        x_exceeded = False
        if x.is_high:
            for check_idx in range(x.index + 1, current_idx + 1):
                if df.iloc[check_idx]['high'] > x.price:
                    x_exceeded = True
                    break
        else:
            for check_idx in range(x.index + 1, current_idx + 1):
                if df.iloc[check_idx]['low'] < x.price:
                    x_exceeded = True
                    break

        if x_exceeded:
            state['invalid'] = True
            state['invalid_reason'] = 'X exceeded before A found'
            return

        # Look for A from our confirmed pivots
        best_a = None
        for pivot in self.confirmed_pivots:
            if pivot.is_high == x.is_high:
                continue
            if pivot.index <= x.index:
                continue
            if state.get('A') and state['A'].index == pivot.index:
                continue

            xa_distance = abs(pivot.price - x.price)
            xa_distance_pct = xa_distance / x.price

            if xa_distance_pct < MIN_XA_DISTANCE_PCT:
                continue

            if best_a is None or pivot.index < best_a['pivot'].index:
                best_a = {
                    'pivot': pivot,
                    'xa_distance_pct': xa_distance_pct
                }

        if best_a:
            a_candidate = best_a['pivot']
            x_exceeded_before_a = False

            if x.is_high:
                for check_idx in range(x.index + 1, a_candidate.index):
                    if df.iloc[check_idx]['high'] > x.price:
                        x_exceeded_before_a = True
                        break
            else:
                for check_idx in range(x.index + 1, a_candidate.index):
                    if df.iloc[check_idx]['low'] < x.price:
                        x_exceeded_before_a = True
                        break

            if x_exceeded_before_a:
                state['invalid'] = True
                state['invalid_reason'] = 'X exceeded before A'
                return

            state['A'] = best_a['pivot']
            state['xa_distance_pct'] = best_a['xa_distance_pct']
            state['stage'] = 'looking_for_B'
            state['xa_candles'] = best_a['pivot'].index - x.index

    def _look_for_b_sequential(self, df: pd.DataFrame, current_idx: int, state: dict):
        """
        B = the first opposite-side pivot after A with enough spacing and
        confirmation (5 or 15 bars, scaled to the XA leg length).

        If price exceeds A before any valid B exists, A is re-anchored to the next
        qualifying pivot (up to MAX_REANCHORS times).
        """
        a = state['A']
        x = state['X']
        state['found_c_candidate'] = False

        # Loop to handle iterative A adjustments
        for _ in range(MAX_REANCHORS):
            price_exceeded_a = False
            first_exceed_idx = None

            if a.is_high:
                for check_idx in range(a.index + 1, current_idx + 1):
                    if df.iloc[check_idx]['high'] >= a.price:
                        price_exceeded_a = True
                        if first_exceed_idx is None:
                            first_exceed_idx = check_idx
                        break
            else:
                for check_idx in range(a.index + 1, current_idx + 1):
                    if df.iloc[check_idx]['low'] <= a.price:
                        price_exceeded_a = True
                        if first_exceed_idx is None:
                            first_exceed_idx = check_idx
                        break

            if not price_exceeded_a:
                break

            # Price exceeded A - check if there's a VALID B before the exceed point
            has_valid_b_before_exceed = False
            xa_candles = a.index - x.index
            required_spacing = 15 if xa_candles >= 15 else 5

            for pot_pivot in self.potential_pivots:
                if ((a.is_high and not pot_pivot['is_high'] or
                     not a.is_high and pot_pivot['is_high']) and
                    pot_pivot['index'] > a.index and
                    pot_pivot['index'] < first_exceed_idx):
                    ab_candles = pot_pivot['index'] - a.index
                    if ab_candles >= required_spacing:
                        has_valid_b_before_exceed = True
                        break

            if not has_valid_b_before_exceed:
                for pivot in self.confirmed_pivots:
                    if ((a.is_high and not pivot.is_high or
                         not a.is_high and pivot.is_high) and
                        pivot.index > a.index and
                        pivot.index < first_exceed_idx):
                        ab_candles = pivot.index - a.index
                        if ab_candles >= required_spacing:
                            has_valid_b_before_exceed = True
                            break

            if has_valid_b_before_exceed:
                break

            # No valid B before price exceeded A, need to adjust A
            next_a = None
            for pivot in self.confirmed_pivots:
                if (pivot.is_high == a.is_high and
                    pivot.index > a.index and
                    pivot.index <= current_idx):
                    xa_distance = abs(pivot.price - x.price)
                    xa_distance_pct = xa_distance / x.price
                    if xa_distance_pct >= MIN_XA_DISTANCE_PCT:
                        if next_a is None or pivot.index < next_a.index:
                            next_a = pivot

            if not next_a or next_a.index == a.index:
                return

            xa_distance = abs(next_a.price - x.price)
            xa_distance_pct = xa_distance / x.price
            state['A'] = next_a
            state['xa_distance_pct'] = xa_distance_pct
            state['xa_candles'] = next_a.index - x.index
            a = next_a

        # Look for B from confirmed pivots
        xa_candles = state.get('xa_candles', a.index - x.index)
        required_conf = 15 if xa_candles >= 15 else 5

        for pivot in self.confirmed_pivots:
            if pivot.is_high == a.is_high:
                continue
            if pivot.index <= a.index:
                continue
            if state.get('B') and state['B'].index == pivot.index:
                continue

            ab_candles = pivot.index - a.index
            if ab_candles < required_conf:
                continue

            has_required_conf = True
            for j in range(1, required_conf + 1):
                if pivot.index - j >= 0:
                    if pivot.is_high:
                        if df.iloc[pivot.index - j]['high'] >= pivot.price:
                            has_required_conf = False
                            break
                    else:
                        if df.iloc[pivot.index - j]['low'] <= pivot.price:
                            has_required_conf = False
                            break
                if pivot.index + j <= current_idx:
                    if pivot.is_high:
                        if df.iloc[pivot.index + j]['high'] >= pivot.price:
                            has_required_conf = False
                            break
                    else:
                        if df.iloc[pivot.index + j]['low'] <= pivot.price:
                            has_required_conf = False
                            break

            if not has_required_conf:
                continue

            price_exceeded_before_b = False
            if a.is_high:
                for check_idx in range(a.index + 1, pivot.index):
                    if df.iloc[check_idx]['high'] >= a.price:
                        price_exceeded_before_b = True
                        break
            else:
                for check_idx in range(a.index + 1, pivot.index):
                    if df.iloc[check_idx]['low'] <= a.price:
                        price_exceeded_before_b = True
                        break

            if price_exceeded_before_b:
                continue

            ab_distance = abs(pivot.price - a.price)
            ab_distance_pct = ab_distance / a.price

            state['B'] = pivot
            state['ab_distance_pct'] = ab_distance_pct
            state['stage'] = 'looking_for_C'
            state['xa_candles'] = xa_candles
            state['found_b_candidate'] = True
            break

    def _look_for_c_sequential(self, df: pd.DataFrame, current_idx: int, state: dict):
        """
        C = the first pivot on A's side after B, with the same spacing and
        confirmation rules. If price exceeds B first, B is re-anchored; the pattern
        is invalidated if that re-anchoring means A was broken.
        """
        b = state['B']
        a = state['A']
        x = state['X']
        state['found_d_candidate'] = False

        # Loop to handle iterative B adjustments
        for _ in range(MAX_REANCHORS):
            price_exceeded_b = False
            first_exceed_idx = None

            if b.is_high:
                for check_idx in range(b.index + 1, current_idx + 1):
                    if df.iloc[check_idx]['high'] >= b.price:
                        price_exceeded_b = True
                        if first_exceed_idx is None:
                            first_exceed_idx = check_idx
                        break
            else:
                for check_idx in range(b.index + 1, current_idx + 1):
                    if df.iloc[check_idx]['low'] <= b.price:
                        price_exceeded_b = True
                        if first_exceed_idx is None:
                            first_exceed_idx = check_idx
                        break

            if not price_exceeded_b:
                break

            # Price exceeded B - check for valid C before exceed
            has_valid_c_before_exceed = False
            xa_candles = a.index - x.index
            required_spacing = 15 if xa_candles >= 15 else 5

            for pot_pivot in self.potential_pivots:
                if ((b.is_high and not pot_pivot['is_high'] or
                     not b.is_high and pot_pivot['is_high']) and
                    pot_pivot['is_high'] == a.is_high and
                    pot_pivot['index'] > b.index and
                    pot_pivot['index'] < first_exceed_idx):
                    bc_candles = pot_pivot['index'] - b.index
                    if bc_candles >= required_spacing:
                        has_valid_c_before_exceed = True
                        break

            if not has_valid_c_before_exceed:
                for pivot in self.confirmed_pivots:
                    if (pivot.is_high == a.is_high and
                        pivot.index > b.index and
                        pivot.index < first_exceed_idx):
                        bc_candles = pivot.index - b.index
                        if bc_candles >= required_spacing:
                            has_valid_c_before_exceed = True
                            break

            if has_valid_c_before_exceed:
                break

            # No valid C, adjust B
            next_b = None
            for pivot in self.confirmed_pivots:
                if (pivot.is_high == b.is_high and
                    pivot.index > b.index and
                    pivot.index <= current_idx):
                    ab_candles = pivot.index - a.index
                    if ab_candles >= required_spacing:
                        if next_b is None or pivot.index < next_b.index:
                            next_b = pivot

            if not next_b or next_b.index == b.index:
                return

            ab_distance = abs(next_b.price - a.price)
            ab_distance_pct = ab_distance / a.price
            state['B'] = next_b
            state['ab_distance_pct'] = ab_distance_pct
            b = next_b

            # Check if A was exceeded before new B
            a_exceeded_before_new_b = False
            if a.is_high:
                for check_idx in range(a.index + 1, b.index):
                    if df.iloc[check_idx]['high'] > a.price:
                        a_exceeded_before_new_b = True
                        break
            else:
                for check_idx in range(a.index + 1, b.index):
                    if df.iloc[check_idx]['low'] < a.price:
                        a_exceeded_before_new_b = True
                        break

            if a_exceeded_before_new_b:
                state['invalid'] = True
                return

        # Look for C
        xa_candles = state.get('xa_candles', a.index - x.index)
        min_c_idx = state.get('min_c_index', b.index + 1)
        required_conf = 15 if xa_candles >= 15 else 5

        for pivot in self.confirmed_pivots:
            if pivot.is_high != a.is_high:
                continue
            if pivot.index < min_c_idx:
                continue
            if state.get('C') and state['C'].index == pivot.index:
                continue

            bc_candles = pivot.index - b.index
            if bc_candles < required_conf:
                continue

            has_required_conf = True
            for j in range(1, required_conf + 1):
                if pivot.index - j >= 0:
                    if pivot.is_high:
                        if df.iloc[pivot.index - j]['high'] >= pivot.price:
                            has_required_conf = False
                            break
                    else:
                        if df.iloc[pivot.index - j]['low'] <= pivot.price:
                            has_required_conf = False
                            break
                if pivot.index + j <= current_idx:
                    if pivot.is_high:
                        if df.iloc[pivot.index + j]['high'] >= pivot.price:
                            has_required_conf = False
                            break
                    else:
                        if df.iloc[pivot.index + j]['low'] <= pivot.price:
                            has_required_conf = False
                            break

            if not has_required_conf:
                continue

            price_exceeded_before_c = False
            if b.is_high:
                for check_idx in range(b.index + 1, pivot.index):
                    if df.iloc[check_idx]['high'] >= b.price:
                        price_exceeded_before_c = True
                        break
            else:
                for check_idx in range(b.index + 1, pivot.index):
                    if df.iloc[check_idx]['low'] <= b.price:
                        price_exceeded_before_c = True
                        break

            if price_exceeded_before_c:
                continue

            bc_distance = abs(pivot.price - b.price)
            bc_distance_pct = bc_distance / b.price

            state['C'] = pivot
            state['bc_distance_pct'] = bc_distance_pct
            state['stage'] = 'looking_for_D'
            state['xa_candles'] = xa_candles
            state['found_c_candidate'] = True
            state.pop('min_c_index', None)
            break

    def _look_for_d_sequential(self, df: pd.DataFrame, current_idx: int, state: dict):
        """
        D = the most extreme qualifying pivot on B's side after C.

        Constraints on the CD leg:
          * duration >= ~65% of the longest of XA/AB/BC, and <= 2x XA
          * size >= MIN_CD_DISTANCE_PCT
          * confirmation before/after D scales with XA length (5/2, 15/2, 15/5)
        Both still-forming (potential) and confirmed pivots are candidates. The
        pattern only completes when no later candidate is more extreme, so a D is
        never "chosen" while price is still extending.
        """
        c = state['C']
        b = state['B']
        a = state['A']
        x = state['X']

        # Loop for C adjustments
        for _ in range(MAX_REANCHORS):
            price_exceeded_c = False
            first_exceed_idx = None

            if c.is_high:
                for check_idx in range(c.index + 1, current_idx + 1):
                    if df.iloc[check_idx]['high'] >= c.price:
                        price_exceeded_c = True
                        if first_exceed_idx is None:
                            first_exceed_idx = check_idx
                        break
            else:
                for check_idx in range(c.index + 1, current_idx + 1):
                    if df.iloc[check_idx]['low'] <= c.price:
                        price_exceeded_c = True
                        if first_exceed_idx is None:
                            first_exceed_idx = check_idx
                        break

            if not price_exceeded_c:
                break

            # Check for valid D before exceed
            has_valid_d_before_exceed = False
            xa_candles = a.index - x.index
            required_spacing = 15 if xa_candles >= 15 else 5

            xa_bars = abs(a.index - x.index)
            ab_bars = abs(b.index - a.index)
            bc_bars = abs(c.index - b.index)
            longest_leg_bars = max(xa_bars, ab_bars, bc_bars)
            min_cd_bars_strict = math.ceil(longest_leg_bars * MIN_CD_TO_LONGEST_LEG)
            min_cd_bars = max(1, min_cd_bars_strict - 1)

            for pot_pivot in self.potential_pivots:
                if (pot_pivot['is_high'] == b.is_high and
                    pot_pivot['index'] > c.index and
                    pot_pivot['index'] < first_exceed_idx):
                    cd_candles = pot_pivot['index'] - c.index
                    if cd_candles >= min_cd_bars and cd_candles >= required_spacing:
                        has_valid_d_before_exceed = True
                        break

            if not has_valid_d_before_exceed:
                for pivot in self.confirmed_pivots:
                    if (pivot.is_high == b.is_high and
                        pivot.index > c.index and
                        pivot.index < first_exceed_idx):
                        cd_candles = pivot.index - c.index
                        if cd_candles >= min_cd_bars and cd_candles >= required_spacing:
                            has_valid_d_before_exceed = True
                            break

            if has_valid_d_before_exceed:
                break

            # Adjust C
            next_c = None
            for pivot in self.confirmed_pivots:
                if (pivot.is_high == c.is_high and
                    pivot.index > c.index and
                    pivot.index <= current_idx):
                    bc_candles = pivot.index - b.index
                    if bc_candles >= required_spacing:
                        if next_c is None or pivot.index < next_c.index:
                            next_c = pivot

            if not next_c or next_c.index == c.index:
                return

            bc_distance = abs(next_c.price - b.price)
            bc_distance_pct = bc_distance / b.price
            state['C'] = next_c
            state['bc_distance_pct'] = bc_distance_pct
            c = next_c

            # Check B and A not exceeded before new C
            b_exceeded_before_new_c = False
            if b.is_high:
                for check_idx in range(b.index + 1, c.index):
                    if df.iloc[check_idx]['high'] > b.price:
                        b_exceeded_before_new_c = True
                        break
            else:
                for check_idx in range(b.index + 1, c.index):
                    if df.iloc[check_idx]['low'] < b.price:
                        b_exceeded_before_new_c = True
                        break

            if b_exceeded_before_new_c:
                state['invalid'] = True
                return

            a_exceeded_before_new_c = False
            if a.is_high:
                for check_idx in range(a.index + 1, c.index):
                    if df.iloc[check_idx]['high'] > a.price:
                        a_exceeded_before_new_c = True
                        break
            else:
                for check_idx in range(a.index + 1, c.index):
                    if df.iloc[check_idx]['low'] < a.price:
                        a_exceeded_before_new_c = True
                        break

            if a_exceeded_before_new_c:
                state['invalid'] = True
                return

        # Look for D candidates
        xa_candles = state.get('xa_candles', a.index - x.index)
        xa_bars = abs(a.index - x.index)
        ab_bars = abs(b.index - a.index)
        bc_bars = abs(c.index - b.index)
        longest_leg_bars = max(xa_bars, ab_bars, bc_bars)

        min_cd_bars_strict = math.ceil(longest_leg_bars * MIN_CD_TO_LONGEST_LEG)
        min_cd_bars = max(1, min_cd_bars_strict - 1)

        if min_cd_bars > xa_bars * 2:
            state['invalid'] = True
            return

        required_conf_cd = 15 if xa_candles >= 15 else 5
        d_candidates = []

        # Check potential pivots
        for pot_pivot in self.potential_pivots:
            if pot_pivot['is_high'] != b.is_high:
                continue
            if pot_pivot['index'] <= c.index:
                continue

            cd_bars = pot_pivot['index'] - c.index
            if cd_bars < required_conf_cd:
                continue
            if cd_bars < min_cd_bars:
                continue
            if cd_bars > xa_bars * 2:
                continue

            # D confirmation requirements
            if xa_candles < 15:
                required_conf_before = 5
                required_conf_after = 2
            elif xa_candles < 20:
                required_conf_before = 15
                required_conf_after = 2
            else:
                required_conf_before = 15
                required_conf_after = 5

            if current_idx - pot_pivot['index'] < required_conf_after:
                continue

            # Check additional confirmation before if needed
            if required_conf_before > 5:
                d_has_proper_before = True
                for j in range(6, required_conf_before + 1):
                    if pot_pivot['index'] - j >= 0:
                        if pot_pivot['is_high']:
                            if df.iloc[pot_pivot['index'] - j]['high'] >= pot_pivot['price']:
                                d_has_proper_before = False
                                break
                        else:
                            if df.iloc[pot_pivot['index'] - j]['low'] <= pot_pivot['price']:
                                d_has_proper_before = False
                                break
                    else:
                        d_has_proper_before = False
                        break

                if not d_has_proper_before:
                    continue

            # Check bars after D
            d_confirmed = True
            for j in range(1, required_conf_after + 1):
                check_idx = pot_pivot['index'] + j
                if check_idx <= current_idx:
                    if pot_pivot['is_high']:
                        if df.iloc[check_idx]['high'] >= pot_pivot['price']:
                            d_confirmed = False
                            break
                    else:
                        if df.iloc[check_idx]['low'] <= pot_pivot['price']:
                            d_confirmed = False
                            break

            if not d_confirmed:
                continue

            # Calculate CD distance
            if pot_pivot['is_high']:
                cd_distance = pot_pivot['price'] - c.price
                cd_distance_pct = cd_distance / pot_pivot['price']
            else:
                cd_distance = c.price - pot_pivot['price']
                cd_distance_pct = cd_distance / c.price

            if cd_distance_pct < MIN_CD_DISTANCE_PCT:
                continue

            d_candidates.append({
                'pivot': Pivot(
                    index=pot_pivot['index'],
                    time=pot_pivot['time'],
                    price=pot_pivot['price'],
                    is_high=pot_pivot['is_high'],
                    label='D'
                ),
                'cd_bars': cd_bars,
                'cd_distance_pct': cd_distance_pct,
                'price': pot_pivot['price']
            })

        # Also check confirmed pivots
        for pivot in self.confirmed_pivots:
            if pivot.is_high != b.is_high:
                continue
            if pivot.index <= c.index:
                continue

            cd_bars = pivot.index - c.index
            if cd_bars < required_conf_cd:
                continue
            if cd_bars < min_cd_bars:
                continue
            if cd_bars > xa_bars * 2:
                continue

            if xa_candles < 15:
                required_conf_before = 5
                required_conf_after = 2
            elif xa_candles < 20:
                required_conf_before = 15
                required_conf_after = 2
            else:
                required_conf_before = 15
                required_conf_after = 5

            if current_idx - pivot.index < required_conf_after:
                continue

            d_has_proper_confirmation = True
            for j in range(1, required_conf_before + 1):
                if pivot.index - j >= 0:
                    if pivot.is_high:
                        if df.iloc[pivot.index - j]['high'] >= pivot.price:
                            d_has_proper_confirmation = False
                            break
                    else:
                        if df.iloc[pivot.index - j]['low'] <= pivot.price:
                            d_has_proper_confirmation = False
                            break

            if not d_has_proper_confirmation:
                continue

            d_confirmed = True
            for j in range(1, required_conf_after + 1):
                check_idx = pivot.index + j
                if check_idx <= current_idx:
                    if pivot.is_high:
                        if df.iloc[check_idx]['high'] >= pivot.price:
                            d_confirmed = False
                            break
                    else:
                        if df.iloc[check_idx]['low'] <= pivot.price:
                            d_confirmed = False
                            break

            if not d_confirmed:
                continue

            if pivot.is_high:
                cd_distance = pivot.price - c.price
                cd_distance_pct = cd_distance / pivot.price
            else:
                cd_distance = c.price - pivot.price
                cd_distance_pct = cd_distance / c.price

            if cd_distance_pct < MIN_CD_DISTANCE_PCT:
                continue

            d_candidates.append({
                'pivot': pivot,
                'cd_bars': cd_bars,
                'cd_distance_pct': cd_distance_pct,
                'price': pivot.price
            })

        # Select best D
        if d_candidates:
            state['found_d_candidate'] = True

            if b.is_high:
                best_d = max(d_candidates, key=lambda x: x['price'])
            else:
                best_d = min(d_candidates, key=lambda x: x['price'])

            selected_pivot = best_d['pivot']
            has_better_after = False

            for other in d_candidates:
                if other['pivot'].index > selected_pivot.index:
                    if b.is_high and other['price'] > selected_pivot.price:
                        has_better_after = True
                        break
                    elif not b.is_high and other['price'] < selected_pivot.price:
                        has_better_after = True
                        break

            if not has_better_after:
                xa_distance_pct = state.get('xa_distance_pct', MIN_XA_DISTANCE_PCT)
                ab_distance_pct = state.get('ab_distance_pct', 0)
                bc_distance_pct = state.get('bc_distance_pct', 0)

                pattern = Pattern(
                    x=x,
                    a=a,
                    b=b,
                    c=c,
                    d=selected_pivot,
                    xa_distance_pct=xa_distance_pct,
                    ab_distance_pct=ab_distance_pct,
                    bc_distance_pct=bc_distance_pct,
                    cd_distance_pct=best_d['cd_distance_pct'],
                    pattern_id=state['pattern_id']
                )

                self.completed_patterns.append(pattern)
                state['completed'] = True
