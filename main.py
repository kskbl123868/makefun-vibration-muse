"""Vibration trend classification and onset estimation.

Reads one JSON line per case from MAKEFUN_INPUT_DIR (<id>.in with keys
"timestamps" and "values") and writes one JSON line per case to
MAKEFUN_OUTPUT_DIR (<id>.out with keys "label" and "onset_time").

Method (standard library only):
  * work in log10 space, where multiplicative level changes are additive;
  * split off low inactive-floor readings at the largest log gap (>= 0.15
    dex) -- a time-separated split is a genuine step, unless the high
    group is too short to confirm a change;
  * apply rules A/B for insufficient_data on the active readings;
  * drop isolated glitches with a 5-reading rolling median;
  * take median values in ~30 equal time bins;
  * baseline from the early bins (upper level when the early bins are
    bimodal, i.e. recurring operating levels); a change is a run of at
    least 3 consecutive non-empty bins above a noise-adaptive threshold,
    with the onset refined to the first bin clearing 10% of the run's
    peak departure;
  * confirm the change (enough readings before/after, spanning enough
    days) and classify its shape: recovered -> spike_recovery, still
    rising -> sustained_rise, otherwise -> step_stable; a tail-only
    departure of 2-5 readings is rule C -> insufficient_data.
"""

import json
import math
import os
import statistics


def _median(xs):
    return statistics.median(xs)


def _quantile(xs, q):
    s = sorted(xs)
    if not s:
        return 0.0
    if len(s) == 1:
        return s[0]
    pos = q * (len(s) - 1)
    lo = int(math.floor(pos))
    hi = int(math.ceil(pos))
    if lo == hi:
        return s[lo]
    return s[lo] * (hi - pos) + s[hi] * (pos - lo)


def classify(timestamps, values):
    pairs = sorted(
        (float(t), math.log10(float(v)))
        for t, v in zip(timestamps, values)
    )
    if len(pairs) < 4:
        return {"label": "insufficient_data", "onset_time": None}

    # --- inactive-floor split: largest log gap (>= 0.15 dex). A time-
    # separated split is a genuine step, not a floor -- unless the
    # high group is too short to confirm a change, in which case the
    # low group is a floor and rule B decides. ---
    logs_sorted = sorted(y for _, y in pairs)
    gap = 0.0
    gap_lo = None
    for a, b in zip(logs_sorted, logs_sorted[1:]):
        if b - a > gap:
            gap, gap_lo = b - a, a
    active = pairs
    if gap >= 0.15 and gap_lo is not None:
        below = [p for p in pairs if p[1] <= gap_lo]
        above = [p for p in pairs if p[1] > gap_lo]
        if below and above:
            separated = max(b[0] for b in below) < min(a[0] for a in above) \
                or max(a[0] for a in above) < min(b[0] for b in below)
            above_span = above[-1][0] - above[0][0]
            if not (separated and above_span >= 14.0):
                active = above

    # --- rules A / B (count glitches: active readings as they are) ---
    if len(active) < 15:
        return {"label": "insufficient_data", "onset_time": None}
    t_first, t_last = active[0][0], active[-1][0]
    if t_last - t_first < 14.0:
        return {"label": "insufficient_data", "onset_time": None}

    # --- isolated-glitch removal (rolling median of 5) ---
    clean = []
    n = len(active)
    for i, (t, y) in enumerate(active):
        lo = max(0, i - 2)
        hi = min(n, i + 3)
        med = _median([active[j][1] for j in range(lo, hi)])
        if abs(y - med) <= 0.35:
            clean.append((t, y))
    if len(clean) < 15:
        return {"label": "insufficient_data", "onset_time": None}

    # --- median-binned series (~30 bins) ---
    span = clean[-1][0] - clean[0][0]
    if span <= 0:
        return {"label": "no_change", "onset_time": None}
    nb = 30
    width = span / nb
    bins = []  # (median time, median log, count)
    for b in range(nb):
        start = clean[0][0] + b * width
        end = start + width
        xs = [p for p in clean if start <= p[0] < end or (b == nb - 1 and p[0] == clean[-1][0])]
        if xs:
            bins.append((_median([p[0] for p in xs]), _median([p[1] for p in xs]), len(xs)))
    if len(bins) < 3:
        return {"label": "no_change", "onset_time": None}

    # --- early baseline ---
    early_cut = clean[0][0] + 0.2 * span
    early = [m for (tc, m, _) in bins if tc <= early_cut]
    if len(early) < 3:
        early = [m for (_, m, _) in bins[:3]]
    spread = _quantile(early, 0.9) - _quantile(early, 0.1)
    if spread > 0.3:
        # Bimodal early bins: recurring operating levels; the change must
        # clear the upper level.
        top = sorted(early)[-max(1, len(early) // 3):]
        base = _median(top)
    else:
        base = _median(early)
    mad = _median([abs(x - _median(early)) for x in early])
    sigma = 1.4826 * mad
    thr = min(max(0.06, 1.5 * sigma), 0.12)

    # --- sustained departure: runs of >=3 consecutive non-empty bins ---
    dep = [m - base for (_, m, _) in bins]
    runs = []
    i = 0
    while i < len(bins):
        if dep[i] > thr:
            j = i
            while j + 1 < len(bins) and dep[j + 1] > thr:
                j += 1
            if j - i + 1 >= 3:
                runs.append((i, j))
            i = j + 1
        else:
            i += 1

    if not runs:
        return _tail_or_no_change(active, clean, base, thr, t_first, t_last)

    # Strongest sustained run.
    bi, bj = max(runs, key=lambda r: _median(dep[r[0]:r[1] + 1]))

    # Onset refinement: the run starts where the series first creeps past
    # the noise threshold, which for a gradual rise is before the true
    # onset (baseline drift). Take the first bin that clears 10% of the
    # run's eventual peak departure -- a step or spike clears it at once,
    # a slow rise only once it is really under way.
    peak_dep = max(dep[bi:bj + 1])
    refined_thr = max(thr, 0.1 * peak_dep)
    onset_bin = bi
    for k in range(max(0, bi - 3), bj + 1):
        if dep[k] > refined_thr:
            onset_bin = k
            break
    onset_time = bins[onset_bin][0]

    # --- confirmation (use the previous bin as the earliest the change
    # could have started, for the post-onset span) ---
    onset_lo = bins[onset_bin - 1][0] if onset_bin > 0 else bins[onset_bin][0]
    pre = [p for p in active if p[0] < onset_lo]
    post = [p for p in active if p[0] >= onset_lo]
    if len(pre) < 6 or (pre and pre[-1][0] - pre[0][0] < 10.0):
        return {"label": "insufficient_data", "onset_time": None}
    if len(post) < 7 or (post and post[-1][0] - post[0][0] < 14.0):
        return {"label": "insufficient_data", "onset_time": None}

    # --- shape: recovered / still rising / plateau ---
    post_bins = bins[onset_bin:]
    peak = max(m for (_, m, _) in post_bins)
    late_bins = post_bins[-3:]
    late = _median([m for (_, m, _) in late_bins])
    pre_bins = bins[max(0, onset_bin - 3):onset_bin]
    local_pre = _median([m for (_, m, _) in pre_bins]) if pre_bins else base
    if peak > local_pre:
        ratio = (late - local_pre) / (peak - local_pre)
    else:
        ratio = 1.0
    if ratio < 0.45:
        return {"label": "spike_recovery", "onset_time": onset_time}
    first_post = _median([m for (_, m, _) in post_bins[:3]])
    if late - first_post > 0.15:
        return {"label": "sustained_rise", "onset_time": onset_time}
    return {"label": "step_stable", "onset_time": onset_time}


def _tail_or_no_change(active, clean, base, thr, t_first, t_last):
    """Rule C: a clear upward departure only at the very end, with 2-5
    elevated active readings, is insufficient_data; otherwise no_change."""
    # Elevated tail readings (glitch-removed), from the end backwards.
    tail = []
    for t, y in reversed(clean):
        if y - base > thr:
            tail.append((t, y))
        else:
            break
    if 2 <= len(tail) <= 5:
        first_tail_t = tail[-1][0]
        before = [p for p in active if p[0] < first_tail_t]
        if before:
            mid = (before[-1][0] + first_tail_t) / 2.0
            if t_last - mid < 7.0:
                return {"label": "insufficient_data", "onset_time": None}
    return {"label": "no_change", "onset_time": None}


def main():
    in_dir = os.environ.get("MAKEFUN_INPUT_DIR", "/input")
    out_dir = os.environ.get("MAKEFUN_OUTPUT_DIR", "/output")
    os.makedirs(out_dir, exist_ok=True)
    for name in sorted(os.listdir(in_dir)):
        if not name.endswith(".in"):
            continue
        stem = name[:-3]
        with open(os.path.join(in_dir, name), encoding="utf-8") as f:
            data = json.loads(f.read())
        result = classify(data["timestamps"], data["values"])
        with open(os.path.join(out_dir, stem + ".out"), "w", encoding="utf-8") as f:
            f.write(json.dumps(result) + "\n")


if __name__ == "__main__":
    main()
