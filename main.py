"""Vibration trend classification and onset estimation.

Reads one JSON line {"timestamps": [...], "values": [...]} from a .in file
in MAKEFUN_INPUT_DIR (default /input) and writes one JSON line
{"label": ..., "onset_time": ...} to the matching .out file in
MAKEFUN_OUTPUT_DIR (default /output).

Approach (all statistics in log10 amplitude, which turns the multiplicative
noise into additive noise):

1.  Separate "active" readings from low inactive floor readings.  The floor
    forms a low cluster separated from the active level in log amplitude
    (found by 2-means clustering, with a separation check so a single cloud
    is never split).  A low cluster counts as floor when its time range
    overlaps the active readings' time range substantially (floor readings
    are interleaved with active ones), when the active level right before
    and right after a low block is the same (an inactive pause, not a level
    change), when it is only a couple of readings, or when it sits far below
    every plausible baseline.  A low block that is a genuine level -- for
    instance the foot of a rise, recognised because the readings after it
    keep climbing -- is kept, so a large real step is not mistaken for
    floor.
2.  Rules A/B: fewer than 15 active readings, or an active span under 14
    days, means insufficient_data whatever the shape.
3.  Isolated glitches are removed for the analysis (a reading far from both
    its neighbours while those neighbours agree with each other), but they
    still count as active readings for rules A/B and for confirmation.
4.  The active series is compressed into time bins (median per bin) and four
    shapes are fitted by least squares: flat, step, two-line ramp, and
    spike (an elevated window with the level returning afterwards).  Only
    splits that could be a confirmed change are considered (at least 6
    readings spanning 10 days before, at least 7 spanning 14 days after).
    A change only counts when its size clears a threshold set above both
    the noise of the level estimates and the "negligible drift" seen in the
    public no-change examples (about 16% in amplitude).
5.  The winning shape is classified: a flat post-change level is a step, a
    post-change level that keeps climbing is a sustained rise, an elevated
    window that returns most of the way to baseline is a spike.  A brief
    decaying elevation is a restart transient, not a spike, and a post level
    that merely returns to a level seen earlier in the series is a return
    to an earlier regime, not a new step.
6.  Onset is refined on the raw active readings around the coarse change
    with a least-squares split scan (iteratively narrowed for ramps, whose
    kink is otherwise biased late), and reported as the midpoint of the two
    readings bracketing the split.
7.  Confirmation: a change needs at least 6 active readings strictly before
    onset spanning at least 10 days and at least 7 at or after onset
    spanning at least 14 days; a spike also needs elevation and recovery
    inside the post-onset group.  An unconfirmed change is
    insufficient_data, except that a brief decaying tail elevation is a
    restart transient and counts as no_change.

Everything is deterministic: no randomness, no clock, no hash-order
dependence, standard library only.
"""

import json
import math
import os
import sys

LABELS = ("sustained_rise", "step_stable", "spike_recovery", "no_change",
          "insufficient_data")

# A change must clear this size (log10 amplitude) to count at all.  The
# public no-change examples drift by ~0.04 log (10%); the smallest real
# step there is ~0.10 log (26%); the threshold sits between them.
MIN_CHANGE = 0.065
# A spike needs an elevated window at least this tall (median) and this long.
SPIKE_MIN_HEIGHT = 0.15
SPIKE_MIN_DAYS = 2.0
SPIKE_MIN_READINGS = 3


def median(xs):
    s = sorted(xs)
    n = len(s)
    if n == 0:
        return 0.0
    m = n // 2
    if n % 2:
        return s[m]
    return 0.5 * (s[m - 1] + s[m])


# --------------------------------------------------------------------------
# Step 1: active vs inactive floor readings
# --------------------------------------------------------------------------

def _two_means(y):
    """Deterministic 2-means clustering of log values.  Returns
    (low_center, high_center, labels) with labels 0/1, or None when the
    values carry no two-cluster structure."""
    n = len(y)
    s = sorted(y)
    c0 = s[n // 4]
    c1 = s[(3 * n) // 4]
    if c1 - c0 < 1e-9:
        return None
    lab = [0] * n
    for _ in range(100):
        changed = False
        for i in range(n):
            d0 = (y[i] - c0) * (y[i] - c0)
            d1 = (y[i] - c1) * (y[i] - c1)
            new = 0 if d0 <= d1 else 1
            if new != lab[i]:
                lab[i] = new
                changed = True
        s0 = [y[i] for i in range(n) if lab[i] == 0]
        s1 = [y[i] for i in range(n) if lab[i] == 1]
        if not s0 or not s1:
            return None
        n0 = sum(s0) / len(s0)
        n1 = sum(s1) / len(s1)
        if abs(n0 - c0) < 1e-12 and abs(n1 - c1) < 1e-12:
            c0, c1 = n0, n1
            break
        c0, c1 = n0, n1
        if not changed:
            break
    if c0 > c1:
        c0, c1 = c1, c0
        lab = [1 - x for x in lab]
    return c0, c1, lab


def detect_active(t, y):
    """Return a list of booleans, True for active readings."""
    n = len(t)
    active = [True] * n
    km = _two_means(y)
    if km is None:
        return active
    c0, c1, lab = km
    if c1 - c0 < 0.30:
        return active
    low_vals = sorted(y[i] for i in range(n) if lab[i] == 0)
    high_vals = sorted(y[i] for i in range(n) if lab[i] == 1)
    if len(low_vals) < 2 or len(high_vals) < 2:
        return active
    # The clusters must be separated, not two halves of one cloud.
    p95 = low_vals[int(0.95 * (len(low_vals) - 1))]
    p05 = high_vals[int(0.05 * (len(high_vals) - 1))]
    if p05 - p95 < 0.05:
        return active
    low = [i for i in range(n) if lab[i] == 0]
    high = [i for i in range(n) if lab[i] == 1]
    lo_t = [t[i] for i in low]
    hi_t = [t[i] for i in high]

    # Interleaving judged by co-occurrence, not by time-range overlap: a
    # single stray reading near a level boundary can stretch a range, but
    # floor readings are interleaved with active ones at the sampling
    # scale, while a genuine level change has its low readings far from
    # any high reading in time.
    def _cooccur_frac():
        if not low or not high:
            return 0.0
        gaps = [t[i + 1] - t[i] for i in range(n - 1)]
        mgap = median(gaps) if gaps else 1.0
        thresh = min(max(3.0 * mgap, 0.5), 5.0)
        lo_t = sorted(t[i] for i in low)
        hi_t = sorted(t[i] for i in high)
        j = 0
        hit = 0
        for lt in lo_t:
            while j < len(hi_t) and hi_t[j] < lt - thresh:
                j += 1
            if j < len(hi_t) and abs(hi_t[j] - lt) <= thresh:
                hit += 1
            elif j > 0 and abs(hi_t[j - 1] - lt) <= thresh:
                hit += 1
        return hit / float(len(lo_t))

    interspersed = _cooccur_frac() >= 0.5

    def _level_near(t_edge, before):
        """Median log value of the active readings on one side of a low
        block's edge (within 30 days).  The median over the whole window
        is robust to a brief spike sitting right at the edge."""
        pool = []
        for i in high:
            if before and t_edge - 30.0 <= t[i] < t_edge:
                pool.append(y[i])
            elif not before and t_edge < t[i] <= t_edge + 30.0:
                pool.append(y[i])
        return median(pool) if len(pool) >= 3 else None

    lo_edge, hi_edge = min(lo_t), max(lo_t)
    before = _level_near(lo_edge, True)
    after = _level_near(hi_edge, False)

    def _trending_up(idxs):
        """True when a group's second half sits clearly above its first."""
        if len(idxs) < 8:
            return False
        vals = [y[i] for i in sorted(idxs, key=lambda i: t[i])]
        h = len(vals) // 2
        return median(vals[h:]) - median(vals[:h]) > 0.10

    is_floor = False
    if interspersed:
        is_floor = True
    elif before is not None and after is not None:
        # Same active level on both sides of the low block: an inactive
        # pause, not a level change.  A low cluster that sits far below
        # both sides is floor even when the sides differ: that is a step
        # across an inactive period, where the step itself makes the
        # sides differ.
        if abs(before - after) <= 0.12:
            is_floor = True
        elif min(before, after) - c0 >= 0.80:
            is_floor = True
    else:
        # A low block at the start or the end of the series.  It is floor
        # when the split is wide and the low values sit far below every
        # plausible baseline; a short high group alone does not prove
        # floor (it may be a spike, whose low cluster is the baseline).
        low_max = max(y[i] for i in low)
        if len(low) <= 3:
            is_floor = True
        elif _trending_up(high):
            # The high group keeps climbing after the low block: the low
            # block is the foot of a rise, not floor.
            is_floor = False
        elif c1 - c0 >= 0.50 and low_max <= math.log10(0.35):
            is_floor = True
    if is_floor:
        for i in low:
            active[i] = False
    else:
        # A low cluster that mixes an active level with floor readings:
        # the 2-means split can land between two active levels (a step)
        # instead of between floor and active.  The floor sub-population
        # sits at a floor absolute level, well below the rest of the
        # cluster; a single gap may be bridged by glitch readings, so
        # judge by level, not by one gap.  Only fire when the sub-group
        # is a minority of the cluster (a whole cluster at a low level
        # is a genuine low operating level, not floor).
        floor_top = math.log10(0.35)
        below = [i for i in low if y[i] <= floor_top]
        if (len(below) >= 3 and len(below) < len(low)
                and median([y[i] for i in low])
                - max(y[i] for i in below) >= 0.20):
            for i in below:
                active[i] = False
    return active


# --------------------------------------------------------------------------
# Step 3: glitch removal (analysis only; counts keep glitches)
# --------------------------------------------------------------------------

def remove_glitches(t, y):
    """Return a keep mask over the active series.  A reading is a glitch
    when it sits far from the local level while the readings on both sides
    agree with each other at that level."""
    n = len(t)
    keep = [True] * n
    if n < 7:
        return keep
    for i in range(n):
        prev = y[max(0, i - 3):i]
        nxt = y[i + 1:i + 4]
        if len(prev) < 2 or len(nxt) < 2:
            continue
        pm = median(prev)
        nm = median(nxt)
        if abs(pm - nm) > 0.20:
            # The neighbours disagree: a genuine transition, not a glitch.
            continue
        level = 0.5 * (pm + nm)
        if abs(y[i] - level) > 0.30:
            keep[i] = False
    return keep


# --------------------------------------------------------------------------
# Step 4: binning and shape fitting (least squares with prefix sums)
# --------------------------------------------------------------------------

def make_bins(t, y, target=100):
    """Time bins with the median log value and a count weight per bin."""
    if not t:
        return [], [], []
    span = t[-1] - t[0]
    if span <= 0:
        return [t[0]], [median(y)], [len(y)]
    width = max(span / float(target), 0.25)
    nb = int(span / width) + 1
    buckets = [[] for _ in range(nb)]
    for ti, yi in zip(t, y):
        k = int((ti - t[0]) / width)
        if k >= nb:
            k = nb - 1
        buckets[k].append(yi)
    bt, by, bw = [], [], []
    for k, b in enumerate(buckets):
        if b:
            bt.append(t[0] + (k + 0.5) * width)
            by.append(median(b))
            bw.append(float(len(b)))
    return bt, by, bw


class Prefix(object):
    """Prefix sums over bins for O(1) interval least-squares fits."""

    def __init__(self, bt, by, bw):
        self.n = len(bt)
        self.W = [0.0]
        self.WY = [0.0]
        self.WY2 = [0.0]
        self.WT = [0.0]
        self.WT2 = [0.0]
        self.WTY = [0.0]
        for w, y, tt in zip(bw, by, bt):
            self.W.append(self.W[-1] + w)
            self.WY.append(self.WY[-1] + w * y)
            self.WY2.append(self.WY2[-1] + w * y * y)
            self.WT.append(self.WT[-1] + w * tt)
            self.WT2.append(self.WT2[-1] + w * tt * tt)
            self.WTY.append(self.WTY[-1] + w * tt * y)

    def _s(self, arr, a, b):
        return arr[b] - arr[a]

    def flat_cost(self, a, b):
        """Least-squares cost of a constant level over bins [a, b)."""
        w = self._s(self.W, a, b)
        if w <= 0:
            return 0.0
        wy = self._s(self.WY, a, b)
        wy2 = self._s(self.WY2, a, b)
        return wy2 - wy * wy / w

    def flat_level(self, a, b):
        w = self._s(self.W, a, b)
        if w <= 0:
            return 0.0
        return self._s(self.WY, a, b) / w

    def line_cost(self, a, b):
        """Least-squares cost of a linear fit over bins [a, b)."""
        w = self._s(self.W, a, b)
        if w <= 0:
            return 0.0
        wy = self._s(self.WY, a, b)
        wy2 = self._s(self.WY2, a, b)
        wt = self._s(self.WT, a, b)
        wt2 = self._s(self.WT2, a, b)
        wty = self._s(self.WTY, a, b)
        den = w * wt2 - wt * wt
        if abs(den) < 1e-12:
            return wy2 - wy * wy / w
        slope = (w * wty - wt * wy) / den
        icept = (wy - slope * wt) / w
        return (wy2 - 2.0 * icept * wy - 2.0 * slope * wty
                + icept * icept * w + 2.0 * icept * slope * wt
                + slope * slope * wt2)

    def line_params(self, a, b):
        w = self._s(self.W, a, b)
        if w <= 0:
            return 0.0, 0.0
        wy = self._s(self.WY, a, b)
        wt = self._s(self.WT, a, b)
        wt2 = self._s(self.WT2, a, b)
        wty = self._s(self.WTY, a, b)
        den = w * wt2 - wt * wt
        if abs(den) < 1e-12:
            return wy / w, 0.0
        slope = (w * wty - wt * wy) / den
        return (wy - slope * wt) / w, slope


def fit_models(bt, by, bw):
    """Fit flat / step / ramp / spike on the binned series.

    Only splits with enough bins on each side to fit are considered; the
    confirmation rules (enough readings spanning enough days) are applied
    later, on the estimated onset, because a tail-only departure that
    fails them is rule C and must still be detected as a change first.
    """
    n = len(bt)
    p = Prefix(bt, by, bw)
    total = p.flat_cost(0, n)
    out = {"flat_cost": total, "n": n, "prefix": p}
    if n < 6:
        return out
    cum = [0.0]
    for w in bw:
        cum.append(cum[-1] + w)

    def ok_split(k):
        # A split must leave a real baseline on both sides: at least
        # three bins and at least ten days each way.  A kink at the very
        # start (or end) is a noise artefact, not a change, and the
        # confirmation rules require ten pre-onset days anyway.
        return (3 <= k <= n - 3 and bt[k] - bt[0] >= 10.0
                and bt[-1] - bt[k] >= 10.0)

    # Step: constant before k, constant from k on.
    best = (float("inf"), -1)
    for k in range(2, n - 1):
        if not ok_split(k):
            continue
        c = p.flat_cost(0, k) + p.flat_cost(k, n)
        if c < best[0]:
            best = (c, k)
    out["step_cost"], out["step_k"] = best
    if best[1] > 0:
        out["step_pre"] = p.flat_level(0, best[1])
        out["step_post"] = p.flat_level(best[1], n)
    else:
        out["step_pre"] = out["step_post"] = p.flat_level(0, n)
    # Ramp: a line before k, another line from k on.  The baseline may
    # itself drift slowly before onset, so the pre segment is a line too.
    best = (float("inf"), -1)
    for k in range(2, n - 1):
        if not ok_split(k):
            continue
        c = p.line_cost(0, k) + p.line_cost(k, n)
        if c < best[0]:
            best = (c, k)
    out["ramp_cost"], out["ramp_k"] = best
    if best[1] > 0:
        icept_pre, slope_pre = p.line_params(0, best[1])
        out["ramp_pre"] = icept_pre + slope_pre * bt[best[1]]
        icept, slope = p.line_params(best[1], n)
        out["ramp_slope"] = slope
        out["ramp_end"] = icept + slope * bt[-1]
        out["ramp_post_rise"] = slope * (bt[-1] - bt[best[1]])
    else:
        out["ramp_pre"] = out["ramp_end"] = p.flat_level(0, n)
        out["ramp_slope"] = 0.0
        out["ramp_post_rise"] = 0.0
    # Three-segment ramp: flat, then a line, then another line.  A rise
    # in two stages or one that accelerates is a single line only on
    # average; the first kink of the three-segment fit is the onset.
    best3 = (float("inf"), -1, -1)
    for k1 in range(3, n - 5):
        if not ok_split(k1):
            continue
        for k2 in range(k1 + 3, n - 2):
            c = (p.flat_cost(0, k1) + p.line_cost(k1, k2)
                 + p.line_cost(k2, n))
            if c < best3[0]:
                best3 = (c, k1, k2)
    out["ramp3_cost"], out["ramp3_k1"], out["ramp3_k2"] = best3
    if best3[1] > 0:
        i1, s1 = p.line_params(best3[1], best3[2])
        _, s2 = p.line_params(best3[2], n)
        out["ramp3_slope1"] = s1
        out["ramp3_slope2"] = s2
        # How much the first line actually rises: a flat first line
        # means the kink is a noise artefact, not a first stage.
        out["ramp3_rise1"] = s1 * (bt[best3[2] - 1] - bt[best3[1]])
    else:
        out["ramp3_slope1"] = 0.0
        out["ramp3_slope2"] = 0.0
        out["ramp3_rise1"] = 0.0
    # Spike: one level outside [k1, k2), another level inside, and the
    # inside level must be above the outside one.
    best = (float("inf"), -1, -1)
    for k1 in range(2, n - 3):
        if not ok_split(k1):
            continue
        for k2 in range(k1 + 2, n - 1):
            w_in = p.W[k2] - p.W[k1]
            if w_in <= 0:
                continue
            wy_in = p.WY[k2] - p.WY[k1]
            in_level = wy_in / w_in
            w_out = (p.W[k1] - p.W[0]) + (p.W[n] - p.W[k2])
            wy_out = (p.WY[k1] - p.WY[0]) + (p.WY[n] - p.WY[k2])
            if w_out <= 0:
                continue
            out_level = wy_out / w_out
            if in_level <= out_level:
                continue
            wy2_out = (p.WY2[k1] - p.WY2[0]) + (p.WY2[n] - p.WY2[k2])
            c_out = wy2_out - wy_out * wy_out / w_out
            c = c_out + p.flat_cost(k1, k2)
            if c < best[0]:
                best = (c, k1, k2)
    out["spike_cost"], out["spike_k1"], out["spike_k2"] = best
    if best[1] > 0:
        k1, k2 = best[1], best[2]
        w_out = (p.W[k1] - p.W[0]) + (p.W[n] - p.W[k2])
        wy_out = (p.WY[k1] - p.WY[0]) + (p.WY[n] - p.WY[k2])
        out["spike_pre"] = wy_out / w_out if w_out > 0 else 0.0
        out["spike_in"] = p.flat_level(k1, k2)
    else:
        out["spike_pre"] = out["spike_in"] = p.flat_level(0, n)
    return out


def noise_sigma(bt, by):
    """Robust noise of bin medians from first differences."""
    if len(by) < 4:
        return 0.02
    d = [by[i + 1] - by[i] for i in range(len(by) - 1)]
    m = median(d)
    mad = median([abs(x - m) for x in d])
    sig = 1.4826 * mad / math.sqrt(2.0)
    return max(sig, 0.005)


# --------------------------------------------------------------------------
# Step 6: onset refinement on raw readings
# --------------------------------------------------------------------------

def _prefix_raw(t, y):
    S1 = [0.0]
    St = [0.0]
    Sy = [0.0]
    Stt = [0.0]
    Sty = [0.0]
    Syy = [0.0]
    for ti, yi in zip(t, y):
        S1.append(S1[-1] + 1.0)
        St.append(St[-1] + ti)
        Sy.append(Sy[-1] + yi)
        Stt.append(Stt[-1] + ti * ti)
        Sty.append(Sty[-1] + ti * yi)
        Syy.append(Syy[-1] + yi * yi)
    return S1, St, Sy, Stt, Sty, Syy


def _flat_cost_raw(S, a, b):
    n = S[0][b] - S[0][a]
    if n <= 0:
        return 0.0
    sy = S[2][b] - S[2][a]
    syy = S[5][b] - S[5][a]
    return syy - sy * sy / n


def _line_cost_raw(S, a, b):
    n = S[0][b] - S[0][a]
    if n <= 0:
        return 0.0
    st = S[1][b] - S[1][a]
    sy = S[2][b] - S[2][a]
    stt = S[3][b] - S[3][a]
    sty = S[4][b] - S[4][a]
    syy = S[5][b] - S[5][a]
    den = n * stt - st * st
    if abs(den) < 1e-12:
        return syy - sy * sy / n
    slope = (n * sty - st * sy) / den
    icept = (sy - slope * st) / n
    return (syy - 2.0 * icept * sy - 2.0 * slope * sty
            + icept * icept * n + 2.0 * icept * slope * st
            + slope * slope * stt)


def _flat_level_raw(S, a, b):
    n = S[0][b] - S[0][a]
    if n <= 0:
        return 0.0
    return (S[2][b] - S[2][a]) / n


def _line_value_raw(S, a, b, x):
    """Value at time x of the least-squares line through readings [a, b)."""
    n = S[0][b] - S[0][a]
    if n <= 0:
        return 0.0
    st = S[1][b] - S[1][a]
    sy = S[2][b] - S[2][a]
    stt = S[3][b] - S[3][a]
    sty = S[4][b] - S[4][a]
    den = n * stt - st * st
    if abs(den) < 1e-12:
        return sy / n
    slope = (n * sty - st * sy) / den
    icept = (sy - slope * st) / n
    return icept + slope * x


def _two_line_split(t, y, lo, hi):
    """Best two-line split of the raw readings inside [lo, hi]; returns the
    midpoint of the two readings bracketing the split, or None."""
    idx = [i for i in range(len(t)) if lo <= t[i] <= hi]
    if len(idx) < 8:
        return None
    tt = [t[i] for i in idx]
    yy = [y[i] for i in idx]
    S = _prefix_raw(tt, yy)
    best = (float("inf"), -1)
    for k in range(3, len(tt) - 2):
        c = _line_cost_raw(S, 0, k) + _line_cost_raw(S, k, len(tt))
        if c < best[0]:
            best = (c, k)
    k = best[1]
    if k <= 0:
        return None
    return 0.5 * (tt[k - 1] + tt[k])


def refine_onset_step(t, y, lo, hi):
    """Best step split of the raw readings inside [lo, hi]; returns the
    midpoint of the two readings bracketing the split, or None."""
    idx = [i for i in range(len(t)) if lo <= t[i] <= hi]
    if len(idx) < 6:
        return None
    tt = [t[i] for i in idx]
    yy = [y[i] for i in idx]
    S = _prefix_raw(tt, yy)
    best = (float("inf"), -1)
    for k in range(3, len(tt) - 2):
        c = _flat_cost_raw(S, 0, k) + _flat_cost_raw(S, k, len(tt))
        if c < best[0]:
            best = (c, k)
    k = best[1]
    if k <= 0:
        return None
    return 0.5 * (tt[k - 1] + tt[k])


def refine_onset_ramp(t, y, s0, t_end, sig):
    """Refine a ramp kink with a flat-then-linear split of the raw readings
    in a window around the coarse kink: the flat pre segment anchors the
    kink where the level first departs from the baseline.  The window is
    kept narrow so a two-stage rise is fitted on its first stage only."""
    width = max(15.0, 0.20 * (t_end - s0))
    idx = [i for i in range(len(t)) if s0 - width <= t[i] <= s0 + width]
    if len(idx) < 8:
        return s0
    tt = [t[i] for i in idx]
    yy = [y[i] for i in idx]
    S = _prefix_raw(tt, yy)
    best = (float("inf"), -1)
    for k in range(3, len(tt) - 2):
        c = _flat_cost_raw(S, 0, k) + _line_cost_raw(S, k, len(tt))
        if c >= best[0]:
            continue
        # The kink is where the level departs from the baseline, so the
        # fitted post line must start at the pre level: a dip before the
        # rise would otherwise put the kink at the dip's start, where
        # the line starts well below the baseline.
        pre_level = _flat_level_raw(S, 0, k)
        line_at_k = _line_value_raw(S, k, len(tt), tt[k])
        if abs(line_at_k - pre_level) > max(0.06, 2.5 * sig):
            continue
        best = (c, k)
    k = best[1]
    if k <= 0:
        return s0
    return 0.5 * (tt[k - 1] + tt[k])


def refine_spike_run(t, y, pre_level, height, t_lo, t_hi):
    """The contiguous run of elevated raw readings around the coarse spike
    window.  Returns (start, end, count, median_level) or None."""
    thr = pre_level + 0.5 * height
    elev = [i for i in range(len(t))
            if t_lo <= t[i] <= t_hi and y[i] > thr]
    if not elev:
        return None
    # Split into runs separated by more than 7 days (a long gap ends the
    # spike; readings after it belong to the recovered level).
    runs = [[elev[0]]]
    for i in elev[1:]:
        if t[i] - t[runs[-1][-1]] <= 7.0:
            runs[-1].append(i)
        else:
            runs.append([i])
    # The run holding the most elevated readings.
    run = max(runs, key=len)
    vals = [y[i] for i in run]
    return (t[run[0]], t[run[-1]], len(run), median(vals))


def tail_rule_c(gt, gy, at, sig):
    """Rule C: a clear upward departure only at the very end, 2 to 5
    elevated active readings, with the last active time less than 7 days
    after the midpoint between the last pre-departure reading and the
    first elevated tail reading.  A decaying tail is a restart transient
    and a tail that returns to an earlier level is a return, neither of
    which triggers C."""
    n = len(gt)
    if n < 20:
        return False
    start_level = median(gy[:7])
    for k in range(2, 6):
        tail = gy[n - k:]
        pre = gy[max(0, n - k - 10):n - k]
        if len(pre) < 5:
            continue
        base_level = median(pre)
        thr = max(0.10, 2.0 * sig)
        if median(tail) - base_level < thr:
            continue
        if min(tail) - base_level < 0.5 * thr:
            continue
        if tail[0] - tail[-1] > 0.15:
            continue
        # A tail that merely returns to the level the series started at
        # is a return to an earlier regime, not a departure.
        if abs(median(tail) - start_level) < max(0.10, 3.0 * sig):
            continue
        # A tail that recovers from a dip is not a departure either: the
        # level before the dip must not sit well above the pre-tail level.
        earlier = gy[max(0, n - k - 30):max(0, n - k - 10)]
        if len(earlier) >= 5:
            if median(earlier) - base_level > max(0.10, 2.0 * sig):
                continue
        t_last = at[-1]
        t_pre = gt[n - k - 1]
        t_first = gt[n - k]
        if t_last - 0.5 * (t_pre + t_first) < 7.0:
            return True
    return False


# --------------------------------------------------------------------------
# Main classification
# --------------------------------------------------------------------------

def classify(timestamps, values):
    n = len(timestamps)
    if n < 4:
        return "insufficient_data", None
    t = list(timestamps)
    y = [math.log10(v) for v in values]

    active = detect_active(t, y)
    at = [t[i] for i in range(n) if active[i]]
    ay = [y[i] for i in range(n) if active[i]]
    if len(at) < 15:
        return "insufficient_data", None
    if at[-1] - at[0] < 14.0:
        return "insufficient_data", None

    keep = remove_glitches(at, ay)
    gt = [at[i] for i in range(len(at)) if keep[i]]
    gy = [ay[i] for i in range(len(at)) if keep[i]]
    if len(gt) < 15:
        gt, gy = at, ay

    bt, by, bw = make_bins(gt, gy)
    if len(bt) < 6:
        return "no_change", None
    sig = noise_sigma(bt, by)
    fit = fit_models(bt, by, bw)
    nbin = len(bt)

    def se_thresh(n1, n2):
        se = sig * math.sqrt(1.0 / max(1, n1) + 1.0 / max(1, n2))
        return max(MIN_CHANGE, 2.0 * se)

    step_size = abs(fit["step_post"] - fit["step_pre"])
    step_thresh = se_thresh(fit["step_k"], nbin - fit["step_k"]) \
        if fit["step_k"] > 0 else 1e9
    ramp_rise = fit["ramp_end"] - fit["ramp_pre"]
    ramp_thresh = se_thresh(fit["ramp_k"], nbin - fit["ramp_k"]) \
        if fit["ramp_k"] > 0 else 1e9
    spike_h = fit["spike_in"] - fit["spike_pre"]
    spike_thresh = max(SPIKE_MIN_HEIGHT,
                       2.0 * sig * math.sqrt(1.0 / 3.0 + 1.0 / max(1, nbin)))

    cands = []
    if fit["step_k"] > 0 and step_size >= step_thresh:
        cands.append(("step", fit["step_cost"]))
    if (fit["ramp_k"] > 0 and ramp_rise >= ramp_thresh
            and fit["ramp_slope"] > 0
            and fit["ramp_post_rise"] >= ramp_thresh):
        cands.append(("ramp", fit["ramp_cost"]))
    if fit["spike_k1"] > 0 and spike_h >= spike_thresh:
        cands.append(("spike", fit["spike_cost"]))
    if not cands:
        if tail_rule_c(gt, gy, at, sig):
            return "insufficient_data", None
        return "no_change", None

    # Prefer the shape that explains the series clearly best.
    cands.sort(key=lambda c: c[1])
    best_name = cands[0][0]
    if "spike" in [c[0] for c in cands]:
        spike_c = fit["spike_cost"]
        other = min([c[1] for c in cands if c[0] != "spike"] or [float("inf")])
        if spike_c < 0.75 * other:
            best_name = "spike"
    if best_name != "spike" and "ramp" in [c[0] for c in cands]:
        # A step's post level is flat, so a ramp that wins on cost alone
        # may only be fitting drift or noise in the post period: require
        # the ramp to keep rising after its kink by a good fraction of
        # the step's jump.  (The rise from the pre level to the end level
        # is not the test: a ramp fitted to a step rises at the kink.)
        ramp_rise = fit["ramp_post_rise"]
        step_size = abs(fit["step_post"] - fit["step_pre"])
        if (fit["ramp_cost"] < 0.75 * fit["step_cost"]
                and ramp_rise >= 0.6 * step_size):
            best_name = "ramp"
        else:
            best_name = "step"

    # A change that ends where it started is a return or a dip, not a
    # lasting change (a spike is the exception: it is defined by returning).
    # Compare the post-change level with the level the series started at,
    # not with the level at the end: a tail-only departure (rule C) ends
    # elevated, while a return ends where it began.  The threshold is the
    # minimum change, not two noise sigmas: a median of seven readings
    # already averages the noise down, and two sigmas rejects genuine
    # small steps.
    m = len(gt)
    start_level = median(gy[:7])
    if best_name in ("step", "ramp"):
        post_level = fit["step_post"] if best_name == "step" else fit["ramp_end"]
        if abs(post_level - start_level) < max(MIN_CHANGE, 1.0 * sig):
            # A rejected candidate may still be a tail-only departure
            # (rule C): check that before settling on no_change.
            if tail_rule_c(gt, gy, at, sig):
                return "insufficient_data", None
            return "no_change", None

    span = gt[-1] - gt[0]
    width = max(span / 100.0, 0.25)
    win = max(20.0, 3.0 * width)

    if best_name == "step":
        k = fit["step_k"]
        coarse = bt[k]
        onset = refine_onset_step(gt, gy, coarse - win, coarse + win)
        if onset is None:
            onset = coarse
        label = "step_stable"
        pre_level = fit["step_pre"]
        post_level = fit["step_post"]
    elif best_name == "ramp":
        # Prefer the first kink of the three-segment fit as the coarse
        # onset: a two-stage or accelerating rise is one line only on
        # average, and the two-line kink lands mid-rise.
        k = fit["ramp_k"]
        # Use the three-segment kink only for a genuinely accelerating
        # rise (second slope clearly steeper than the first): a dip
        # before a linear rise also improves the three-segment cost,
        # but its second slope is shallower, not steeper.
        if (fit["ramp3_k1"] > 0
                and fit["ramp3_cost"] < 0.90 * fit["ramp_cost"]
                and fit["ramp3_slope1"] > 0
                and fit["ramp3_slope2"] > 1.5 * fit["ramp3_slope1"]
                and fit["ramp3_rise1"] > max(0.04, 0.5 * sig)
                and fit["ramp3_slope1"] > 0.20 * fit["ramp_slope"]
                and bt[fit["ramp3_k1"]] - bt[0] >= 10.0):
            k = fit["ramp3_k1"]
        coarse = bt[k]
        onset = refine_onset_ramp(gt, gy, coarse, gt[-1], sig)
        if onset is None:
            onset = coarse
        label = "sustained_rise"
        pre_level = fit["ramp_pre"]
        post_level = fit["ramp_end"]
    else:
        k1, k2 = fit["spike_k1"], fit["spike_k2"]
        run = refine_spike_run(gt, gy, fit["spike_pre"], spike_h,
                               bt[k1] - 10.0, bt[k2 - 1] + 10.0)
        if run is None:
            return "no_change", None
        r_start, r_end, r_count, r_level = run
        if r_count < SPIKE_MIN_READINGS or r_end - r_start < SPIKE_MIN_DAYS:
            return "no_change", None
        # A decaying elevation is a restart transient, not a spike.
        vals = [gy[i] for i in range(len(gt))
                if r_start - 0.5 <= gt[i] <= r_end + 0.5]
        half = len(vals) // 2
        if half >= 2 and median(vals[:half]) - median(vals[half:]) > 0.15:
            return "no_change", None
        # The spike's onset is the start of the elevated run: a flat+flat
        # split is the wrong model for three levels (it lands at the
        # spike's end).  Use the midpoint bracketing the first elevated
        # reading.
        i_run = next(i for i in range(len(gt)) if abs(gt[i] - r_start) < 1e-9)
        onset = 0.5 * (gt[i_run - 1] + gt[i_run]) if i_run > 0 else r_start
        label = "spike_recovery"
        pre_level = fit["spike_pre"]
        post_level = pre_level

    if onset is None:
        return "no_change", None
    onset = min(max(onset, t[0]), t[-1])

    # Shape guards.
    if label == "step_stable":
        if post_level < pre_level:
            if tail_rule_c(gt, gy, at, sig):
                return "insufficient_data", None
            return "no_change", None
        post = [gy[i] for i in range(len(gt)) if gt[i] >= onset]
        if len(post) >= 8:
            h1 = median(post[:len(post) // 2])
            h2 = median(post[len(post) // 2:])
            if h2 - h1 >= max(MIN_CHANGE, 2.0 * sig):
                label = "sustained_rise"
        # A post level that merely returns to an earlier level is a return
        # to an earlier regime, not a new step.
        early = [gy[i] for i in range(len(gt))
                 if gt[i] <= gt[0] + 0.15 * span]
        if len(early) >= 4:
            e_level = median(early)
            if (abs(post_level - e_level) <= max(0.06, 2.0 * sig)
                    and abs(pre_level - e_level) >= step_thresh):
                if tail_rule_c(gt, gy, at, sig):
                    return "insufficient_data", None
                return "no_change", None
    elif label == "sustained_rise":
        if post_level <= pre_level:
            return "no_change", None

    # Confirmation (rules use active readings, glitches included).
    pre = [ti for ti in at if ti < onset]
    post = [ti for ti in at if ti >= onset]
    if len(pre) < 6 or (pre and pre[-1] - pre[0] < 10.0):
        return "insufficient_data", None
    if len(post) < 7 or (post and post[-1] - post[0] < 14.0):
        # A tail-only departure: a decaying one is a restart transient
        # (no_change); a departure that stays up is rule C.
        post_y = [ay[i] for i in range(len(at)) if at[i] >= onset]
        if len(post_y) < 2:
            return "no_change", None
        half = len(post_y) // 2
        if half >= 1 and median(post_y[:half]) - median(post_y[half:]) > 0.12:
            return "no_change", None
        return "insufficient_data", None
    if label in ("step_stable", "sustained_rise"):
        # The post-onset readings themselves must sit above the pre
        # level, and not only in the last few readings: a kink placed
        # early (so the post group is mostly baseline readings plus a
        # tail-only departure) is not a confirmed change.  Judge the
        # core of the post period, the first three quarters of its time
        # span, so a tail alone cannot carry the check.
        pre_y = [ay[i] for i in range(len(at)) if at[i] < onset]
        post_span = at[-1] - onset
        core = [(at[i], ay[i]) for i in range(len(at))
                if onset <= at[i] <= onset + 0.75 * post_span]
        core_y = [y for (_, y) in core]
        core_ok = False
        if pre_y and len(core_y) >= 3:
            # A step: the core sits at the post level, well above pre.
            # A ramp: the core rises through the post period.
            if median(core_y) - median(pre_y) >= max(0.05, 1.5 * sig):
                core_ok = True
            else:
                third = max(1, len(core) // 3)
                first = median([y for (_, y) in core[:third]])
                last = median([y for (_, y) in core[-third:]])
                if last - first >= max(0.04, 1.0 * sig):
                    core_ok = True
        if not core_ok:
            post_y = [ay[i] for i in range(len(at)) if at[i] >= onset]
            half = len(post_y) // 2
            if half >= 1 and median(post_y[:half]) - median(post_y[half:]) > 0.12:
                return "no_change", None
            return "insufficient_data", None
    if label == "spike_recovery":
        post_y = [ay[i] for i in range(len(at)) if at[i] >= onset]
        if not post_y:
            return "insufficient_data", None
        peak = max(post_y)
        tail_y = post_y[len(post_y) * 3 // 4:]
        tail_level = median(tail_y) if tail_y else pre_level
        if peak - pre_level < SPIKE_MIN_HEIGHT:
            return "insufficient_data", None
        if tail_level - pre_level > 0.5 * (peak - pre_level):
            return "insufficient_data", None

    return label, onset


def main():
    in_dir = os.environ.get("MAKEFUN_INPUT_DIR", "/input")
    out_dir = os.environ.get("MAKEFUN_OUTPUT_DIR", "/output")
    try:
        names = sorted(f for f in os.listdir(in_dir) if f.endswith(".in"))
    except OSError:
        return 0
    os.makedirs(out_dir, exist_ok=True)
    for name in names:
        with open(os.path.join(in_dir, name), "r", encoding="utf-8") as f:
            data = json.load(f)
        label, onset = classify(data["timestamps"], data["values"])
        if label in ("sustained_rise", "step_stable", "spike_recovery"):
            if onset is None:
                onset = data["timestamps"][0]
        else:
            onset = None
        out = {"label": label, "onset_time": onset}
        with open(os.path.join(out_dir, name[:-3] + ".out"), "w",
                  encoding="utf-8") as f:
            f.write(json.dumps(out) + "\n")
    return 0


if __name__ == "__main__":
    sys.exit(main())
