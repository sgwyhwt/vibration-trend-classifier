#!/usr/bin/env python3
"""Vibration trend classification and onset estimation.

Reads one JSON line per .in file in MAKEFUN_INPUT_DIR (default /input):
{"timestamps": [...elapsed days...], "values": [...amplitudes...]}
and writes {"label": ..., "onset_time": ...} to the matching .out file in
MAKEFUN_OUTPUT_DIR (default /output).

Method (all in log10 amplitude, where the generator's baselines are tight
and floor readings sit ~1 dex below the active level):
  1. Drop low "floor" readings (inactive periods) via the largest log-gap
     below 0.35 amplitude, falling back to an absolute 0.13 floor.
  2. Drop isolated single-reading glitches / dips (both neighbours far away).
  3. Rules A/B (insufficient_data) on the active readings.
  4. Baseline = 10th percentile of binned medians; find runs of bins clearly
     above baseline. A run to the end is a step or a rise; a run that
     returns to baseline is a spike (long, multi-reading) or a transient
     (brief -> no_change); a tail-only run of 2-5 readings is rule C
     (insufficient_data).
  5. Onset: midpoint of the last baseline / first elevated reading for
     step and spike; a flat-then-linear profile fit for a rise.
Only the Python standard library is used. Deterministic, no network.
"""
import json
import math
import os
import sys

LABELS = ("sustained_rise", "step_stable", "spike_recovery",
          "no_change", "insufficient_data")
DEP = 0.07          # clear-departure threshold, in log10 amplitude
FLOOR_ABS = 0.35    # a floor cluster's top value never exceeds this
FLOOR_FALLBACK = 0.13


def med(a):
    s = sorted(a)
    n = len(s)
    if n == 0:
        return 0.0
    return s[n // 2] if n % 2 else 0.5 * (s[n // 2 - 1] + s[n // 2])


def quantile(a, p):
    s = sorted(a)
    if not s:
        return 0.0
    i = min(len(s) - 1, max(0, int(p * len(s))))
    return s[i]


def huber(r, d=0.05):
    a = abs(r)
    return 0.5 * r * r if a <= d else d * (a - 0.5 * d)


def theil_sen(xs, ys):
    """Robust slope/intercept; xs, ys short lists (binned data)."""
    n = len(xs)
    if n < 2:
        return 0.0, (ys[0] if ys else 0.0)
    slopes = []
    for i in range(n):
        for j in range(i + 1, n):
            if xs[j] != xs[i]:
                slopes.append((ys[j] - ys[i]) / (xs[j] - xs[i]))
    b = med(slopes) if slopes else 0.0
    a = med([y - b * x for x, y in zip(xs, ys)])
    return b, a


def floor_active(ys):
    """Return a boolean list: True where the reading is active (not floor)."""
    n = len(ys)
    order = sorted(range(n), key=lambda i: ys[i])
    sy = [ys[i] for i in order]
    best_gap = 0.0
    best_thr = None
    for i in range(n - 1):
        gap = sy[i + 1] - sy[i]
        # lower side must be a genuinely low cluster, in absolute terms
        if gap >= 0.22 and 10.0 ** sy[i] <= FLOOR_ABS and gap > best_gap:
            best_gap = gap
            best_thr = sy[i]
    if best_thr is not None:
        return [y > best_thr for y in ys]
    # no separated low cluster: only ultra-low readings can be floor
    return [10.0 ** y >= FLOOR_FALLBACK for y in ys]


def drop_isolated(ts, ys, span=0.30, max_dt=10.0):
    """Drop readings far from both time-neighbours (glitch up, dip down)."""
    n = len(ys)
    keep = [True] * n
    for i in range(n):
        lo = None
        hi = None
        if i > 0 and ts[i] - ts[i - 1] <= max_dt:
            lo = ys[i - 1]
        if i + 1 < n and ts[i + 1] - ts[i] <= max_dt:
            hi = ys[i + 1]
        if lo is None or hi is None:
            continue
        if ys[i] - max(lo, hi) > span or min(lo, hi) - ys[i] > span:
            keep[i] = False
    return keep


def make_bins(ts, ys):
    """Group consecutive readings into bins of ~equal count; median per bin."""
    n = len(ts)
    bs = max(3, n // 48) if n >= 12 else 3
    bt, by = [], []
    for i in range(0, n, bs):
        seg_t = ts[i:i + bs]
        seg_y = ys[i:i + bs]
        bt.append(med(seg_t))
        by.append(med(seg_y))
    return bt, by


def runs_above(bt, by, thr):
    """Contiguous runs of bins with value > thr; merge 1-bin gaps.

    Runs separated by more than 7 days stay separate: a wander upswing
    weeks before a real change is not part of it.
    """
    runs = []
    i = 0
    n = len(by)
    while i < n:
        if by[i] > thr:
            j = i
            while j + 1 < n and by[j + 1] > thr:
                j += 1
            runs.append([i, j])
            i = j + 1
        else:
            i += 1
    merged = []
    for r in runs:
        if (merged and r[0] - merged[-1][1] <= 2 and
                bt[r[0]] - bt[merged[-1][1]] <= 7.0):
            merged[-1][1] = r[1]
        else:
            merged.append(list(r))
    return merged


def first_elevated(ts, ys, base, thr, after_t=None):
    """First index whose reading is clearly elevated and sustained.

    Returns (j, last_baseline_index) or (None, None). A glitch (next
    readings back at baseline) does not count as elevated.
    """
    n = len(ts)
    for j in range(n):
        if after_t is not None and ts[j] < after_t:
            continue
        if ys[j] <= base + thr:
            continue
        nxt = ys[j + 1:j + 6]
        if len(nxt) >= 3 and med(nxt) <= base + 0.05:
            continue  # isolated spike, not a sustained departure
        if len(nxt) >= 3 and sum(1 for v in nxt if v > base + 0.05) < 2:
            continue
        last_base = None
        for k in range(j - 1, -1, -1):
            if ys[k] <= base + 0.05:
                last_base = k
                break
        return j, last_base
    return None, None


def midpoint_onset(ts, ys, base, thr, after_t=None):
    j, lb = first_elevated(ts, ys, base, thr, after_t)
    if j is None:
        return None
    if lb is None:
        return ts[j]
    return 0.5 * (ts[lb] + ts[j])


def _ls(xs, ys):
    n = len(xs)
    mx = sum(xs) / n
    my = sum(ys) / n
    sxx = sum((x - mx) ** 2 for x in xs)
    if sxx == 0:
        return 0.0, my
    b = sum((x - mx) * (y - my) for x, y in zip(xs, ys)) / sxx
    return b, my - b * mx


def rise_onset(tc, yc, bt, by, k0):
    """Windowed kink scan for a rise onset.

    For each candidate tau near the run start, take the readings in a
    12-day window each side: the pre level is the local median (the
    baseline wanders on ~10-day scales, so a global level biases the
    kink early) and the post slope is a trimmed least-squares fit,
    continuous with the pre level at tau. The tau minimising the Huber
    loss over the window wins. Scanned over bin centres only, so it
    stays fast even for 30000 readings.
    """
    best = None
    # The kink is near the run start: a later steep segment is a second
    # stage (or an end wander upswing), not the onset. Scan only
    # [run_start - 12d, run_start + 30d].
    t_lo = bt[k0] - 12.0
    t_hi = bt[k0] + 30.0
    for k in range(max(0, k0 - 3), len(bt)):
        tau = bt[k]
        if tau < t_lo or tau > t_hi:
            continue
        for win in (12.0, 20.0, 35.0):
            pre = [y for t, y in zip(tc, yc) if tau - win <= t < tau]
            post = [(t, y) for t, y in zip(tc, yc) if tau <= t < tau + win]
            if len(pre) >= 4 and len(post) >= 4:
                break
        else:
            continue
        lvl = med(pre)
        b, a = _ls([t for t, _ in post], [y for _, y in post])
        res = [y - (a + b * t) for t, y in post]
        s = 1.4826 * med([abs(r - med(res)) for r in res]) or 0.02
        post2 = [(t, y) for (t, y), r in zip(post, res) if abs(r) < 3 * s]
        if len(post2) >= 4:
            b, a = _ls([t for t, _ in post2], [y for _, y in post2])
        a2 = lvl - b * tau
        loss = 0.0
        for t, y in zip(tc, yc):
            if tau - win <= t < tau + win:
                pred = lvl if t < tau else a2 + b * t
                loss += huber(y - pred)
        if b <= 0:
            loss += 1.0
        if best is None or loss < best[0]:
            best = (loss, tau)
    if best is None:
        return None
    return best[1]


def classify(ts, vs):
    ys = [math.log10(v) for v in vs]
    act = floor_active(ys)
    ta = [t for t, a in zip(ts, act) if a]
    ya = [y for y, a in zip(ys, act) if a]
    if len(ta) < 15 or ta[-1] - ta[0] < 14.0:
        return "insufficient_data", None
    keep = drop_isolated(ta, ya)
    tc = [t for t, k in zip(ta, keep) if k]
    yc = [y for y, k in zip(ya, keep) if k]
    if len(tc) < 15:
        tc, yc = ta, ya
    # robust noise scale from consecutive differences
    diffs = [abs(yc[i + 1] - yc[i]) for i in range(len(yc) - 1)]
    sigma = 1.4826 * med(diffs) / math.sqrt(2.0) if diffs else 0.03
    sigma = min(max(sigma, 0.01), 0.15)
    bt, by = make_bins(tc, yc)
    # baseline: average of the 25th percentile of all bins and the
    # trimmed median of the bins in the first 20% of the time span.
    # The time-based early window stays pre-change even for a sparse
    # series whose first bins already span most of the series; the
    # trimming drops a brief restart transient from those bins.
    span = bt[-1] - bt[0] if len(bt) > 1 else 0.0
    early = [y for t, y in zip(bt, by) if t <= bt[0] + 0.2 * span]
    if len(early) >= 3:
        es = sorted(early)
        drop = max(1, len(es) // 4) if len(es) >= 4 else 0
        base_early = med(es[:len(es) - drop]) if drop else med(es)
    else:
        base_early = med(by)
    base = 0.5 * (quantile(by, 0.25) + base_early)
    thr = max(DEP, 3.5 * sigma / math.sqrt(3.0))
    runs = runs_above(bt, by, base + thr)
    if not runs:
        return "no_change", None

    def run_stats(r):
        i, j = r
        t0, t1 = bt[i], bt[j]
        elev = [(t, y) for t, y in zip(tc, yc)
                if t0 - 1.0 <= t <= t1 + 1.0 and y > base + thr]
        return {
            "bins": (i, j),
            "peak": max(by[i:j + 1]) - base,
            "mean_dep": med(by[i:j + 1]) - base,
            "span_days": t1 - t0,
            "elev_count": len(elev),
            "elev_span": (elev[-1][0] - elev[0][0]) if len(elev) >= 2 else 0.0,
        }

    stats = [run_stats(r) for r in runs]
    # A significant run: above baseline on aggregate, and either long
    # enough that correlated wander cannot fake it, or tall enough, or
    # backed by several elevated raw readings over 2+ days. A lone
    # 1-bin wander upswing (peak ~thr) is not significant.
    def is_sig(s):
        if s["mean_dep"] <= thr or s["peak"] <= thr:
            return False
        return (s["span_days"] >= 7.0 or s["peak"] > thr + 0.05 or
                (s["elev_count"] >= 4 and s["elev_span"] >= 2.0))

    sig = [s for s in stats if is_sig(s)]
    if not sig:
        return "no_change", None

    # Does the series end elevated (a persistent change) or back at
    # baseline (a bump)? Judged by the level of the last bins, not by
    # whether the last bin happens to sit inside a run: a wander dip
    # in the final bin must not turn a step into a spike.
    end_elev = med(by[-3:]) > base + thr if len(by) >= 3 else by[-1] > base + thr

    if end_elev:
        # onset run: the earliest significant run after which the
        # series stays elevated (>=80% of later bins above base+thr/2,
        # so a wander dip inside a step plateau does not split it).
        onset_run = None
        for s in sig:
            i, _ = s["bins"]
            later = by[i:]
            frac = sum(1 for y in later if y > base + thr * 0.5) / len(later)
            if frac >= 0.8:
                onset_run = s
                break
        if onset_run is None:
            onset_run = sig[-1]
        i, _ = onset_run["bins"]
        # rule C: the whole final departure is only 2-5 elevated
        # readings -> insufficient_data (unless it is a return to an
        # earlier high regime or a decaying transient -> no_change).
        j0, _ = first_elevated(tc, yc, base, thr, after_t=bt[max(0, i - 1)])
        if j0 is not None:
            tail_elev = [(t, y) for t, y in zip(tc[j0:], yc[j0:])
                         if y > base + thr]
            if 2 <= len(tail_elev) <= 5:
                tail_lvl = med([y for _, y in tail_elev])
                early_bins = [y for t, y in zip(bt, by)
                              if t < bt[i] - 7.0]
                if early_bins and abs(tail_lvl - max(early_bins)) < 0.05:
                    return "no_change", None
                if tail_elev[-1][1] <= base + thr:
                    return "no_change", None
                return "insufficient_data", None
        post_t, post_y = bt[i:], by[i:]
        m = len(post_t)
        third = max(1, m // 3)
        early_lvl = med(post_y[:third])
        mid_lvl = med(post_y[third:2 * third]) if m >= 3 else early_lvl
        late_lvl = med(post_y[2 * third:]) if m >= 3 else med(post_y[-2:])
        end_b, _ = theil_sen(post_t[2 * third:] if m >= 3 else post_t,
                             post_y[2 * third:] if m >= 3 else post_y)
        is_rise = (late_lvl - mid_lvl > 0.08) or \
            (late_lvl - early_lvl > 0.08 and end_b > 0.0004) or \
            (end_b > 0.0015 and late_lvl - early_lvl > 0.04)
        if is_rise:
            onset = rise_onset(tc, yc, bt, by, i)
            if onset is None:
                onset = midpoint_onset(tc, yc, base, thr)
            label = "sustained_rise"
        else:
            onset = midpoint_onset(tc, yc, base, thr,
                                   after_t=bt[max(0, i - 1)])
            label = "step_stable"
        if onset is None:
            return "no_change", None
        if not support_ok(tc, onset):
            return "insufficient_data", None
        return label, clamp(onset, ts[0], ts[-1])

    # --- bump(s) that return to baseline: spike or transient ---
    # A restart transient decays monotonically from its first reading;
    # a genuine spike sustains (or rises to) its level. A decaying bump
    # is a transient, never a spike.
    def decaying(elev):
        if len(elev) < 4:
            return False
        h = len(elev) // 2
        return med([y for _, y in elev[h:]]) < \
            med([y for _, y in elev[:h]]) - 0.06

    def bump_elev(s):
        i, j = s["bins"]
        t0, t1 = bt[i], bt[j]
        return [(t, y) for t, y in zip(tc, yc)
                if t0 - 1.0 <= t <= t1 + 1.0 and y > base + thr]

    def spike_like(s):
        return (s["peak"] > thr and s["elev_count"] >= 6 and
                s["elev_span"] >= 2.5 and not decaying(bump_elev(s)))

    def spike_relaxed(s):
        return (s["peak"] >= 0.20 and s["elev_count"] >= 4 and
                s["elev_span"] >= 2.0 and not decaying(bump_elev(s)))

    strong = [s for s in sig if spike_like(s)]
    chosen = None
    if len(strong) == 1:
        chosen = strong[0]
    elif len(strong) > 1:
        return "no_change", None  # recurring elevations, no one spike
    else:
        relaxed = [s for s in sig if spike_relaxed(s)]
        if len(relaxed) == 1:
            chosen = relaxed[0]
    if chosen is not None:
        i, _ = chosen["bins"]
        onset = midpoint_onset(tc, yc, base, thr, after_t=bt[max(0, i - 1)])
        if onset is None:
            return "no_change", None
        if not support_ok(tc, onset):
            return "insufficient_data", None
        return "spike_recovery", clamp(onset, ts[0], ts[-1])

    # Fallback: bin medians dilute a spike whose elevated readings are
    # a minority of their bins. Look for a raw cluster of elevated
    # readings instead (glitches are single readings, so >=3 in a
    # cluster is a genuine event; a decaying cluster is a transient).
    elev_thr = base + max(thr, 0.10)
    clusters = []
    cur = []
    for t, y in zip(tc, yc):
        if y > elev_thr:
            if cur and t - cur[-1][0] > 4.0:
                clusters.append(cur)
                cur = []
            cur.append((t, y))
    if cur:
        clusters.append(cur)
    spikes = []
    for c in clusters:
        peak = max(y for _, y in c) - base
        span = c[-1][0] - c[0][0] if len(c) >= 2 else 0.0
        if decaying(c):
            continue
        if (len(c) >= 4 and span >= 2.0 and peak >= 0.18) or \
                (len(c) >= 3 and peak >= 0.25):
            spikes.append(c)
    if len(spikes) == 1:
        c = spikes[0]
        onset = midpoint_onset(tc, yc, base, thr, after_t=c[0][0] - 3.0)
        if onset is None:
            onset = c[0][0]
        if not support_ok(tc, onset):
            return "insufficient_data", None
        return "spike_recovery", clamp(onset, ts[0], ts[-1])
    return "no_change", None


def elev_y(elev):
    return [y for _, y in elev]


def early_top(early, base):
    # the highest sustained level seen earlier (top quartile of early bins)
    return [y for y in early if y > base + 0.05]


def support_ok(tc, onset):
    pre = [t for t in tc if t < onset]
    post = [t for t in tc if t >= onset]
    if len(pre) < 6 or len(post) < 7:
        return False
    if len(pre) >= 2 and pre[-1] - pre[0] < 10.0:
        return False
    if len(post) >= 2 and post[-1] - post[0] < 14.0:
        return False
    return True


def clamp(x, lo, hi):
    return lo if x < lo else hi if x > hi else x


def solve_case(data):
    ts = data["timestamps"]
    vs = data["values"]
    label, onset = classify(ts, vs)
    if label in ("sustained_rise", "step_stable", "spike_recovery"):
        if onset is None:
            label, onset = "no_change", None
        else:
            onset = round(float(onset), 4)
    else:
        onset = None
    return {"label": label, "onset_time": onset}


def main():
    in_dir = os.environ.get("MAKEFUN_INPUT_DIR", "/input")
    out_dir = os.environ.get("MAKEFUN_OUTPUT_DIR", "/output")
    os.makedirs(out_dir, exist_ok=True)
    for name in sorted(os.listdir(in_dir)):
        if not name.endswith(".in"):
            continue
        stem = name[:-3]
        with open(os.path.join(in_dir, name), "r", encoding="utf-8") as f:
            data = json.loads(f.read())
        out = solve_case(data)
        with open(os.path.join(out_dir, stem + ".out"), "w",
                  encoding="utf-8") as f:
            f.write(json.dumps(out) + "\n")


if __name__ == "__main__":
    main()
