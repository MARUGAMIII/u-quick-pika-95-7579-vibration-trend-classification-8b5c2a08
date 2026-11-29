"""Vibration trend classification and onset estimation.

Reads one JSON line {"timestamps": [...], "values": [...]} from a .in file
in MAKEFUN_INPUT_DIR (default /input) and writes one JSON line
{"label": ..., "onset_time": ...} to the matching .out file in
MAKEFUN_OUTPUT_DIR (default /output).

Pure Python 3.13 standard library, deterministic: no randomness, no clock,
no network, no environment-dependent iteration order.

Method (all in log10 space, where level changes are multiplicative):
  1. Split off low "floor" readings logged while the machine is inactive.
     Candidate splits are the large multiplicative gaps in the sorted
     values, tried largest first; a split is accepted as floor only when
     the upper level is far above the lower one, or the lower readings
     are interleaved in time with the upper ones (measured in the
     middle of the lower group's time range, so a dense pre-step block
     does not qualify), or the lower readings come later (a downward
     move is never one of the brief's upward changes), and only when
     the lower group is a single cluster. A big upward step is
     therefore never mistaken for floor.
  2. Apply the brief's insufficient-data rules A (fewer than 15 active
     readings) and B (active span under 14 days).
  3. Drop isolated sensor glitches (a reading far from both agreeing
     neighbours) for the analysis, keeping them for the rule A/B counts.
  4. Scan for the first sustained departure from two trailing baselines
     (a 12-reading median and a 21-day median, so daily/weekly cycles
     and recurring operating levels do not look like a change), with
     persistence over the next readings, rejecting small bumps that
     return to baseline and restart transients that decay back.
  5. Confirm the departure (at least 7 readings at/after onset spanning
     at least 14 days) or apply rule C (2-5 elevated tail readings inside
     7 days) and the ambiguous zone; anything unconfirmed is
     insufficient_data. A later abrupt second jump (or a jump across a
     gap) after a flat stretch redates the departure: an early cycle
     peak is not the change.
  6. Classify the confirmed shape from the post-onset quartiles:
     recovery toward baseline -> spike_recovery, late level clearly above
     the mid level -> sustained_rise, otherwise step_stable. A rise whose
     departure is a marginal cycle peak on an oscillating pre-series has
     its onset refined by walking back from the strong climb to the last
     reading at the plateau level; otherwise the onset is refined by
     walking back to the first sustained crossing of the baseline level
     (brief noise dips tolerated).
  7. If no departure is found at all, a global quartile check catches a
     slow monotone rise the local scan missed.
  8. Onset is the midpoint between the first elevated reading and the
     last input reading before it, counting floor readings too: the
     checker's bracketing interval is over all input readings, so a
     change across a long inactive gap is bracketed by the floor reading
     just before it, not by the last active reading days earlier.
"""

import bisect
import json
import math
import os
import sys

# Departure trigger: smoothed level above the trailing baseline by this
# many dex (0.05 dex ~= 12%). Real changes in the examples are >= 0.10
# dex; negligible drift and cycle wobble stay below it.
TRIG_DEX = 0.05
TRIG_LONG_DEX = 0.06
TRIG_SHORT_MIN_DEX = 0.03
# A bump / spike must peak at least this far above baseline to count as
# a real elevation rather than an operating level or cycle peak.
ELEV_MIN_DEX = 0.15
# Floor/active split: a log gap of at least this size is a candidate.
FLOOR_GAP_DEX = 0.35
# A gap split is floor (not a step) when the level ratio is at least this.
FLOOR_RATIO = 6.0
# Otsu fallback acceptance bounds.
OTSU_SEP_DEX = 0.45
OTSU_LOWER_RANGE_DEX = 0.9
# Long trailing baseline window (covers daily/weekly cycles).
LONG_DAYS = 21.0


def median(vals):
    s = sorted(vals)
    n = len(s)
    if n == 0:
        return 0.0
    m = n // 2
    if n % 2:
        return s[m]
    return (s[m - 1] + s[m]) / 2.0


def _interleaving_fraction(ts, lower_idx, upper_times):
    """Middle interleaving: fraction of the lower readings in the middle
    half of the lower group's time range that have an upper reading
    within 7 days. Floor readings are interleaved throughout the series,
    so their middle is surrounded by active readings; a pre-step block
    only touches the upper level near the transition, so its middle is
    far from any upper reading."""
    if not upper_times or not lower_idx:
        return 0.0
    lower_times = sorted(ts[i] for i in lower_idx)
    q1 = lower_times[len(lower_times) // 4]
    q3 = lower_times[(3 * len(lower_times)) // 4]
    mid = [t for t in lower_times if q1 <= t <= q3]
    if not mid:
        mid = lower_times
    near = 0
    for t in mid:
        p = bisect.bisect_left(upper_times, t)
        if p < len(upper_times) and upper_times[p] - t <= 7.0:
            near += 1
        elif p > 0 and t - upper_times[p - 1] <= 7.0:
            near += 1
    return near / len(mid)


def detect_floor(ts, values):
    """Return a boolean list: True where the reading is a floor reading."""
    n = len(values)
    floor = [False] * n
    if n < 4:
        return floor
    logs = [math.log10(v) if v > 0 else -12.0 for v in values]
    order = sorted(range(n), key=lambda i: logs[i])
    slog = [logs[i] for i in order]
    # Candidate splits: large log gaps, largest first.
    cands = []
    for k in range(n - 1):
        gap = slog[k + 1] - slog[k]
        if gap >= FLOOR_GAP_DEX and k + 1 >= 1 and n - k - 1 >= 3:
            cands.append((gap, k))
    cands.sort(reverse=True)
    # slog is already sorted, so the medians of the two groups at a split
    # are O(1) index lookups, and the largest internal gap of the lower
    # group is a prefix maximum of the adjacent gaps (both used to be
    # recomputed per candidate, which is quadratic on long series).
    pref_gap = [0.0] * n
    for i in range(1, n):
        g = slog[i] - slog[i - 1]
        pref_gap[i] = g if g > pref_gap[i - 1] else pref_gap[i - 1]

    def _slog_median(a, b):
        # median of the sorted slice slog[a:b] (b > a), O(1).
        cnt = b - a
        mid = a + cnt // 2
        if cnt % 2:
            return slog[mid]
        return (slog[mid - 1] + slog[mid]) / 2.0

    for gap, k in cands:
        lower_idx = order[:k + 1]
        upper_idx = order[k + 1:]
        # The lower group must be a single cluster: if it contains a
        # large internal gap of its own, this split is cutting through a
        # multi-level series (e.g. a step plus its floor), not isolating
        # the floor.
        if k + 1 >= 5 and pref_gap[k] >= FLOOR_GAP_DEX:
            continue
        lo_med = _slog_median(0, k + 1)
        hi_med = _slog_median(k + 1, n)
        ratio = 10 ** (hi_med - lo_med)
        lower_times = [ts[i] for i in lower_idx]
        upper_times = sorted(ts[i] for i in upper_idx)
        inter = _interleaving_fraction(ts, lower_idx, upper_times)
        lower_late = median(lower_times) > median(upper_times)
        if ratio >= FLOOR_RATIO or inter >= 0.25 or lower_late:
            for idx in lower_idx:
                floor[idx] = True
            return floor
    # Fallback: two-class split on log values (best Otsu threshold).
    # Prefix sums make the per-split means O(1); recomputing sum() over
    # both groups for every split is quadratic on long series (the
    # 30 000-reading cap would blow the 1.2 s time cap).
    lo_v, hi_v = slog[0], slog[-1]
    if hi_v - lo_v < OTSU_SEP_DEX:
        return floor
    ps = [0.0] * (n + 1)
    for i in range(n):
        ps[i + 1] = ps[i] + slog[i]
    total = ps[n]
    best = None
    for k in range(n - 1):
        if k + 1 < 2 or k + 1 > 0.7 * n:
            continue
        m_lo = ps[k + 1] / (k + 1)
        m_hi = (total - ps[k + 1]) / (n - k - 1)
        sep = m_hi - m_lo
        if sep < OTSU_SEP_DEX:
            continue
        if slog[k] - slog[0] > OTSU_LOWER_RANGE_DEX:
            continue
        w_lo = (k + 1) / n
        w_hi = (n - k - 1) / n
        score = w_lo * w_hi * sep * sep
        if best is None or score > best[0]:
            best = (score, k)
    if best is None:
        return floor
    k = best[1]
    lower_idx = set(order[:k + 1])
    upper_times = sorted(ts[i] for i in range(n) if i not in lower_idx)
    if not upper_times:
        return floor
    if _interleaving_fraction(ts, lower_idx, upper_times) >= 0.25:
        for idx in lower_idx:
            floor[idx] = True
    return floor


def remove_glitches(ts, ys):
    """Boolean list: True where the reading is an isolated glitch.

    A glitch deviates from both agreeing neighbours by > 0.35 dex while
    the neighbours agree within 0.15 dex.
    """
    n = len(ts)
    glitch = [False] * n
    for i in range(1, n - 1):
        if ts[i] - ts[i - 1] > 5.0 or ts[i + 1] - ts[i] > 5.0:
            continue
        mid = (ys[i - 1] + ys[i + 1]) / 2.0
        if abs(ys[i] - mid) > 0.35 and abs(ys[i - 1] - ys[i + 1]) < 0.15:
            glitch[i] = True
    return glitch


def rolling_median(ys, win=5):
    n = len(ys)
    half = win // 2
    out = []
    for i in range(n):
        a = max(0, i - half)
        b = min(n, i + half + 1)
        out.append(median(ys[a:b]))
    return out


def _returns_to_baseline(sm, cts, i, b, max_readings=20, max_days=25.0):
    """First index >= i where the smoothed series has returned to
    baseline (3 consecutive values <= b + 0.05), within a bounded
    horizon. Return (return_index, bump_peak) or (None, peak_so_far)."""
    run = 0
    peak = sm[i]
    j = i + 1
    limit = min(len(sm), i + 1 + max_readings)
    while j < limit and cts[j] - cts[i] <= max_days:
        if sm[j] > peak:
            peak = sm[j]
        if sm[j] <= b + 0.05:
            run += 1
            if run >= 3:
                return j - 2, peak
        else:
            run = 0
        j += 1
    return None, peak


def _baselines(cts, sm, i):
    """(short, long) trailing baselines at index i, in log space."""
    b_short = median(sm[max(0, i - 12):i])
    win = [sm[j] for j in range(max(0, i - 30), i)
           if cts[i] - cts[j] <= LONG_DAYS]
    if len(win) < 6:
        return b_short, b_short
    return b_short, median(win)


def _scan_departure(cts, sm, start=6):
    """First index i >= start that is a sustained departure, or None."""
    m = len(cts)
    i = start
    while i < m:
        lo = max(0, i - 12)
        if len(sm[lo:i]) < 6:
            i += 1
            continue
        b_short, b_long = _baselines(cts, sm, i)
        if sm[i] - b_long <= TRIG_LONG_DEX \
                or sm[i] - b_short <= TRIG_SHORT_MIN_DEX:
            i += 1
            continue
        nxt = sm[i:i + 5]
        need = min(3, len(nxt))
        if len(nxt) < 2 or sum(1 for v in nxt if v - b_short > TRIG_DEX) < need:
            i += 1
            continue
        # Bump guard: a small elevation that returns to baseline is an
        # operating level / cycle peak, not a change.
        ret, bump_peak = _returns_to_baseline(sm, cts, i, b_short)
        if ret is not None and bump_peak - b_short < ELEV_MIN_DEX:
            i += 1
            continue
        # Restart transient guard: a gap right before the departure and a
        # fast decay back to baseline within 6 days.
        gap_before = cts[i] - cts[i - 1] if i > 0 else 0.0
        if gap_before >= 4.0:
            decayed = False
            for j in range(i + 1, m):
                if cts[j] - cts[i] > 6.0:
                    break
                if sm[j] <= b_short + TRIG_DEX:
                    decayed = True
                    break
            if decayed:
                i += 1
                continue
        return i
    return None


def _redate_second_jump(cts, sm, dep):
    """A later abrupt second jump (or a jump across a gap) after a flat
    stretch means the first candidate was a cycle peak, not the change.
    Return the redated departure index or None."""
    m = len(cts)
    if dep + 3 >= m - 1:
        return None
    level = median(sm[dep:dep + 3])
    # Prefix sums of the smoothed series, so the level of the stretch
    # between the two candidates is O(1) per candidate instead of a
    # median over a growing slice (quadratic on long series). The mean
    # is used here, not the median: sm is already a 5-reading rolling
    # median, so its stretches are symmetric enough that mean and
    # median agree well inside the 0.08 dex tolerance below.
    psm = [0.0] * (m + 1)
    for i in range(m):
        psm[i + 1] = psm[i] + sm[i]

    def _between_mean(a, b):
        if b <= a:
            return None
        return (psm[b] - psm[a]) / (b - a)

    # Jump across a long inactive gap: the first reading after the gap
    # is already clearly elevated and the level stays up. The redated
    # departure must still be confirmable (enough readings after it).
    for g in range(dep + 1, m):
        if cts[g] - cts[g - 1] < 5.0:
            continue
        if m - g < 7 or cts[-1] - cts[g] < 14.0:
            continue
        nxt = sm[g:g + 5]
        if len(nxt) >= 2 and sm[g] - level > 0.05 \
                and median(nxt) - level > math.log10(1.2):
            bm = _between_mean(dep + 3, g)
            if g - (dep + 3) < 3 or bm - level <= 0.08:
                return g
    for j in range(dep + 3, m - 1):
        if m - j < 7 or cts[-1] - cts[j] < 14.0:
            continue
        nxt = sm[j:j + 5]
        if len(nxt) < 2:
            continue
        post_level = median(nxt)
        # The level between the two candidates may sit below the first
        # candidate's (peak) level, but not much above it: a rise climbs
        # through it, a cycle peak sits on a flat level.
        # (The stretch itself is never sliced: copying sm[dep+3:j] per
        # candidate is quadratic on long series. Its first/last pairs
        # are read by index below.)
        bm = _between_mean(dep + 3, j)
        flat = (j - (dep + 3) < 3 or bm - level <= 0.08)
        if not flat:
            continue
        # The stretch between the two candidates must not trend upward:
        # a rise creeps up through it, a cycle peak sits on a flat level.
        if j - (dep + 3) >= 4:
            first = median(sm[dep + 3:dep + 5])
            last = median(sm[j - 2:j])
            if last - first > 0.05:
                continue
        # The jump is measured over two smoothed steps: the rolling
        # median spreads a sharp jump over neighbouring readings.
        abrupt = post_level - level > math.log10(1.5) \
            and j >= 2 and sm[j] - sm[j - 2] > 0.08
        if abrupt:
            return j
    return None


def _rise_onset_refine(cts, sm, dep, b_pre):
    """Refine a rise's onset. The local scan fires late on gradual
    rises, so the onset is recovered from the series itself.

    First, if the departure sits on a flat plateau that precedes the
    climb and the departure itself is marginal on top of an oscillating
    pre-series (a cycle peak fired before the rise), walk back from the
    strong climb to the last reading at the plateau level.
    Otherwise, walk back from the departure while the smoothed level
    stays above the baseline by 0.02 dex: the first sustained crossing
    of that level is the rise's start (a cycle trough can only push it
    a few days late, inside the checker's tolerance). Returns a time
    or None."""
    n = len(cts)
    marginal = sm[dep] - b_pre < 0.10
    pre = sm[max(0, dep - 10):dep]
    oscillating = len(pre) >= 4 and max(pre) - min(pre) > 0.08
    # The pre-departure level itself must already sit above the baseline:
    # that is a cycle peak firing before the rise. On a gradual rise the
    # pre-departure level is still at the baseline, and the walk-back
    # would wrongly jump to the stronger climb.
    pre_level = median(sm[max(0, dep - 5):dep]) if dep >= 1 else b_pre
    pre_elevated = pre_level - b_pre > 0.04
    if marginal and oscillating and pre_elevated and dep + 5 < n:
        level = median(sm[dep:dep + 5])
        head = sm[dep:dep + 8]
        if len(head) >= 4:
            inside = sum(1 for v in head if abs(v - level) <= 0.04)
            tail = sm[dep + 5:dep + 10]
            if inside >= 4 and tail and median(tail) > level + 0.04:
                strong = None
                for j in range(dep, n):
                    if sm[j] > level + 0.10:
                        strong = j
                        break
                if strong is not None:
                    j = strong - 1
                    while j >= dep - 1:
                        if sm[j] <= level + 0.03:
                            if j + 1 < n:
                                return (cts[j] + cts[j + 1]) / 2.0
                            return None
                        j -= 1
    # Backward crossing scan, tolerating brief (<= 4 reading) noise dips
    # but stopping at a sustained return to baseline. A cycle trough
    # lasts 5-7 readings, so a 3-4 reading dip is noise, not a return.
    c = dep
    run_start = dep
    dip = 0
    while c - 1 >= 0:
        if sm[c - 1] > b_pre + 0.02:
            c -= 1
            run_start = c
            dip = 0
        else:
            dip += 1
            if dip >= 5:
                break
            c -= 1
    c = run_start
    if c < dep and c >= 6 and cts[c - 1] - cts[0] >= 10.0:
        return (cts[c - 1] + cts[c]) / 2.0
    return None


def _kink_onset(cts, sm):
    """Flat-then-rising kink fit over the whole series (for a slow rise
    the local scan missed). Returns the break midpoint time or None."""
    t = cts
    s = sm
    n = len(t)
    if n < 12:
        return None
    ps = [0.0] * (n + 1)
    ps2 = [0.0] * (n + 1)
    pt = [0.0] * (n + 1)
    pt2 = [0.0] * (n + 1)
    pts = [0.0] * (n + 1)
    for j in range(n):
        ps[j + 1] = ps[j] + s[j]
        ps2[j + 1] = ps2[j] + s[j] * s[j]
        pt[j + 1] = pt[j] + t[j]
        pt2[j + 1] = pt2[j] + t[j] * t[j]
        pts[j + 1] = pts[j] + t[j] * s[j]

    def sse_flat(a, b):
        c = b - a
        if c <= 0:
            return 0.0
        tot = ps[b] - ps[a]
        tot2 = ps2[b] - ps2[a]
        return tot2 - tot * tot / c

    def line_fit(a, b):
        c = b - a
        if c < 2:
            return None
        st = pt[b] - pt[a]
        st2 = pt2[b] - pt2[a]
        ss = ps[b] - ps[a]
        sts = pts[b] - pts[a]
        den = c * st2 - st * st
        if den == 0:
            return None
        slope = (c * sts - st * ss) / den
        inter = (ss - slope * st) / c
        sse = (ps2[b] - ps2[a]) - 2 * inter * ss - 2 * slope * sts \
            + c * inter * inter + 2 * inter * slope * st \
            + slope * slope * st2
        return sse, slope

    best = None
    for k in range(6, n - 4):
        if t[k - 1] - t[0] < 10.0:
            continue
        lf = line_fit(k, n)
        if lf is None:
            continue
        sse_line, slope = lf
        if slope <= 0.002:
            continue
        total = sse_flat(0, k) + sse_line
        if best is None or total < best[0]:
            best = (total, k)
    if best is None:
        return None
    k = best[1]
    return (t[k - 1] + t[k]) / 2.0


def classify(ts, vs):
    """Return (label, onset_time_or_None). ts sorted ascending, vs > 0."""
    n = len(ts)
    if n == 0:
        return "insufficient_data", None
    logs = [math.log10(v) if v > 0 else -12.0 for v in vs]

    floor = detect_floor(ts, vs)
    act_idx = [i for i in range(n) if not floor[i]]
    # Rule A: fewer than 15 active readings.
    if len(act_idx) < 15:
        return "insufficient_data", None
    ats = [ts[i] for i in act_idx]
    # Rule B: active span under 14 days (glitches kept as timestamps).
    if ats[-1] - ats[0] < 14.0:
        return "insufficient_data", None

    ays = [logs[i] for i in act_idx]
    glitch = remove_glitches(ats, ays)
    cts = [t for t, g in zip(ats, glitch) if not g]
    cys = [y for y, g in zip(ays, glitch) if not g]
    m = len(cts)
    if m < 15:
        return "insufficient_data", None
    sm = rolling_median(cys, 5)

    dep = _scan_departure(cts, sm)
    if dep is None:
        return _slow_rise_backstop(cts, sm)

    # Pre-onset confirmation: >= 6 readings spanning >= 10 days. If the
    # first candidate fails it, it was an early bump: keep scanning.
    while dep is not None and (dep < 6 or cts[dep - 1] - cts[0] < 10.0):
        dep = _scan_departure(cts, sm, start=dep + 1)
    if dep is None:
        return _slow_rise_backstop(cts, sm)

    dep = _finalize_departure(cts, sm, ats, dep)
    if dep is None:
        return _slow_rise_backstop(cts, sm)
    return _decide(ts, cts, sm, ats, dep)


def _onset_time(full_ts, dep_time):
    """Onset as the midpoint between the first elevated reading and the
    last input reading before it, counting floor readings too: the
    checker's bracketing interval is over all input readings, so a
    change across a long inactive gap is bracketed by the floor reading
    just before it, not by the last active reading days earlier."""
    p = bisect.bisect_left(full_ts, dep_time)
    if p > 0:
        return (full_ts[p - 1] + dep_time) / 2.0
    return dep_time


def _finalize_departure(cts, sm, ats, dep):
    """Apply the second-jump redate, then re-check the pre-onset
    confirmation. Returns the final departure index or None."""
    new_dep = _redate_second_jump(cts, sm, dep)
    if new_dep is not None:
        dep = new_dep
    while dep is not None and (dep < 6 or cts[dep - 1] - cts[0] < 10.0):
        dep = _scan_departure(cts, sm, start=dep + 1)
        if dep is not None:
            nd = _redate_second_jump(cts, sm, dep)
            if nd is not None:
                dep = nd
    return dep


def _decide(full_ts, cts, sm, ats, dep):
    """Confirmation, rule C and shape classification for a departure."""
    m = len(cts)
    b_pre = median(sm[:dep])
    post_n = m - dep
    post_span = cts[-1] - cts[dep]
    onset = _onset_time(full_ts, cts[dep])

    if post_n >= 7 and post_span >= 14.0:
        return shape_classify(cts, sm, dep, b_pre, onset)

    # Rule C / ambiguous tail. Tail span uses the full active timestamps
    # (glitches included).
    t_first = cts[dep]
    t_prev = cts[dep - 1]
    tail_span = ats[-1] - (t_prev + t_first) / 2.0
    if 2 <= post_n <= 5 and tail_span < 7.0:
        # Return to an earlier high regime: the tail level was seen before.
        tail_level = median(sm[dep:])
        prev_max = max(sm[:dep]) if dep > 0 else -1e9
        if tail_level <= prev_max + 0.03:
            return "no_change", None
        # Restart transient at the very end: a long gap right before it.
        if t_first - t_prev >= 5.0:
            return "no_change", None
        return "insufficient_data", None
    # Ambiguous zone between C and confirmation.
    return "insufficient_data", None


def _slow_rise_backstop(cts, sm):
    """Catch a slow monotone rise the local scan missed: the time
    quartiles of the smoothed series climb steadily and by a lot."""
    m = len(cts)
    q = m // 4
    if q < 3:
        return "no_change", None
    q1 = median(sm[:q])
    q2 = median(sm[q:2 * q])
    q3 = median(sm[2 * q:3 * q])
    q4 = median(sm[3 * q:])
    if q4 - q1 > 0.15 and q4 - q3 > 0.03 and q3 - q2 > 0.02 \
            and q2 - q1 > -0.02:
        onset = _kink_onset(cts, sm)
        if onset is not None:
            return "sustained_rise", round(onset, 4)
    return "no_change", None


def shape_classify(cts, sm, dep, b_pre, onset):
    post = sm[dep:]
    peak = max(post)
    elevation = peak - b_pre
    # Quartiles of the post-onset smoothed series (by reading count).
    q = len(post) // 4
    if q >= 1:
        q2 = median(post[q:2 * q])
        q4 = median(post[3 * q:])
    else:
        q2 = q4 = median(post)
    late = q4
    # Spike: a genuine multi-reading, multi-day elevation that recovers
    # toward the earlier baseline.
    if elevation >= ELEV_MIN_DEX and late - b_pre < max(0.05, 0.5 * elevation) \
            and peak - late > 0.10:
        above = [cts[k] for k in range(dep, len(cts))
                 if sm[k] - b_pre > 0.08]
        if len(above) >= 3 and above[-1] - above[0] >= 2.0:
            return "spike_recovery", round(onset, 4)
    # Sustained rise: the late level is clearly above the mid level.
    if q4 - q2 > 0.05 and late - b_pre > 0.05:
        refined = _rise_onset_refine(cts, sm, dep, b_pre)
        if refined is not None:
            return "sustained_rise", round(refined, 4)
        return "sustained_rise", round(onset, 4)
    # Step: a persistent higher plateau.
    if late - b_pre > 0.05:
        return "step_stable", round(onset, 4)
    return "no_change", None


def solve_one(data):
    ts = data["timestamps"]
    vs = data["values"]
    pairs = sorted(zip(ts, vs))
    ts = [p[0] for p in pairs]
    vs = [p[1] for p in pairs]
    label, onset = classify(ts, vs)
    if label in ("sustained_rise", "step_stable", "spike_recovery"):
        if onset is None:
            label, onset = "no_change", None
    else:
        onset = None
    return {"label": label, "onset_time": onset}


def main():
    in_dir = os.environ.get("MAKEFUN_INPUT_DIR", "/input")
    out_dir = os.environ.get("MAKEFUN_OUTPUT_DIR", "/output")
    names = sorted(f for f in os.listdir(in_dir) if f.endswith(".in"))
    if not names:
        return 0
    os.makedirs(out_dir, exist_ok=True)
    for name in names:
        with open(os.path.join(in_dir, name), "r", encoding="utf-8") as fh:
            data = json.load(fh)
        ans = solve_one(data)
        stem = name[:-3]
        with open(os.path.join(out_dir, stem + ".out"), "w",
                  encoding="utf-8") as fh:
            fh.write(json.dumps(ans, separators=(",", ":")) + "\n")
    return 0


if __name__ == "__main__":
    sys.exit(main())
