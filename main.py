"""Undervisited Radar: rank the next Roblox breakout.

Stdlib-only entry. Loads a gradient-boosted tree ensemble (weights.json,
fitted offline on the kit's 12 practice snapshots) and, for each snapshot,
ranks the eligible games (visits < 25000) likeliest to pass 100,000 visits
within the following 30 days.

Reads /input/<id>.in (or argv paths for local testing) and writes
{"ranked": [...]} to /output/<id>.out. Deterministic, no randomness.
"""

import bisect
import json
import math
import os
import sys

MAX_VISITS = 25000
TARGET_VISITS = 100000
N_FEATURES = 28


def _mean(xs):
    return sum(xs) / len(xs) if xs else 0.0


def _ols(ts, ys):
    """Ordinary least squares of ys on ts. Returns (slope, intercept, r2)."""
    n = len(ts)
    if n == 0:
        return 0.0, 0.0, 0.0
    mt = _mean(ts)
    my = _mean(ys)
    sxx = sum((t - mt) ** 2 for t in ts)
    if sxx <= 0.0:
        return 0.0, my, 0.0
    sxy = sum((t - mt) * (y - my) for t, y in zip(ts, ys))
    slope = sxy / sxx
    intercept = my - slope * mt
    ss_tot = sum((y - my) ** 2 for y in ys)
    if ss_tot <= 0.0:
        return slope, intercept, 0.0
    ss_res = sum((y - (intercept + slope * t)) ** 2 for t, y in zip(ts, ys))
    r2 = 1.0 - ss_res / ss_tot
    return slope, intercept, r2


def game_features(g, drift):
    """28 features for one game record. drift is the platform drift of the
    whole snapshot (log of total daily visits last day / first day)."""
    d = [float(x) for x in g["daily_visits"]]
    n = len(d)
    V = float(g["visits"])
    F = float(g["favorites"])
    S = float(g["avg_session_min"])
    A = float(g["days_since_release"])

    logs = [math.log1p(x) for x in d]
    ts = list(range(n))
    slope14, intercept14, r2_14 = _ols(ts, logs)
    last7 = logs[-7:]
    slope7, _i7, r2_7 = _ols(list(range(len(last7))), last7)
    last4 = logs[-4:]
    slope4, _i4, _r4 = _ols(list(range(len(last4))), last4)

    # Trimmed slope: drop the single biggest day, OLS on the rest (original t).
    imax = max(range(n), key=lambda i: d[i])
    t_trim = [t for t in ts if t != imax]
    y_trim = [logs[t] for t in t_trim]
    slope_trim, _it, _rt = _ols(t_trim, y_trim)

    level_now = intercept14 + slope14 * (n - 1)

    # 30-day projection from the fitted log line, slope clipped.
    slope_c = min(0.3, max(-0.05, slope14))
    proj = 0.0
    for k in range(1, 31):
        proj += math.exp(intercept14 + slope_c * (n - 1 + k))
    proj_gap = math.log(V + proj) - math.log(TARGET_VISITS)

    # Slope a game would need so its daily level reaches the daily rate
    # that closes the gap to 100k in 30 days, measured 15 days out.
    need_daily = max((TARGET_VISITS - V) / 30.0, 1.0)
    req_slope = (math.log(need_daily) - level_now) / 15.0

    mean_all = _mean(d)
    mean3 = _mean(d[-3:])
    mean7 = _mean(d[-7:])
    first3 = _mean(d[:3])
    mx = max(d) if d else 0.0
    var = _mean([(x - mean_all) ** 2 for x in d])
    std = math.sqrt(var)
    n_pos = sum(1 for x in d if x > 0)
    n_up = sum(1 for i in range(1, n) if d[i] > d[i - 1])
    ratio = mx / max(mean_all, 1.0)

    return [
        math.log1p(V),                                        # 1
        math.log(TARGET_VISITS) - math.log(max(V, 1.0)),      # 2
        math.log1p(d[-1]),                                    # 3
        math.log1p(mean3),                                    # 4
        math.log1p(mean7),                                    # 5
        math.log1p(mean_all),                                 # 6
        slope14,                                              # 7
        slope7,                                               # 8
        slope4,                                               # 9
        r2_14,                                                # 10
        r2_7,                                                 # 11
        slope_trim,                                           # 12
        intercept14,                                          # 13
        level_now,                                            # 14
        proj_gap,                                             # 15
        req_slope,                                            # 16
        slope14 - req_slope,                                  # 17
        F / max(V, 1.0),                                      # 18
        math.log1p(F),                                        # 19
        S,                                                    # 20
        math.log(A),                                          # 21
        n_pos / n if n else 0.0,                              # 22
        ratio,                                                # 23
        math.log1p(ratio),                                    # 24
        math.log((mean3 + 1.0) / (first3 + 1.0)),              # 25
        std / max(mean_all, 1.0),                             # 26
        n_up / (n - 1) if n > 1 else 0.0,                     # 27
        drift,                                                # 28
    ]


def _bin_row(feats, edges):
    return [bisect.bisect_right(edges[j], feats[j]) for j in range(len(feats))]


def predict_probs(weights, feat_rows):
    """Score feature rows with the stored GBT; returns probabilities."""
    edges = weights["edges"]
    trees = weights["trees"]
    init = weights["init"]
    probs = []
    for feats in feat_rows:
        binned = _bin_row(feats, edges)
        raw = init
        for tree in trees:
            node = tree[0]
            while node[0] >= 0:
                # node: [feature, bin_threshold, left, right, leaf_value]
                node = tree[node[2]] if binned[node[0]] <= node[1] else tree[node[3]]
            raw += node[4]
        probs.append(1.0 / (1.0 + math.exp(-raw)))
    return probs


def picks_from_probs(probs, gids, weights, drift):
    """Mirror of the fitting script's pick logic."""
    gate = weights.get("gate_top3", 0.15)
    gate_drift = weights.get("gate_drift", 0.07)
    min_picks = weights.get("min_picks", 3)
    max_picks = weights.get("max_picks", 10)
    if drift is not None and drift < gate_drift:
        return []
    order = sorted(range(len(probs)), key=lambda i: (-probs[i], gids[i]))
    top3 = sum(probs[i] for i in order[:3])
    if top3 < gate:
        return []
    k = int(round(sum(probs)))
    k = max(min_picks, min(max_picks, k))
    k = min(k, len(order))
    return [gids[i] for i in order[:k]]


def drift_of(snap):
    games = snap["games"]
    first = sum(float(g["daily_visits"][0]) + 1.0 for g in games)
    last = sum(float(g["daily_visits"][-1]) + 1.0 for g in games)
    return math.log(last / first) if first > 0 else 0.0


def rank_snapshot(snap, weights):
    drift = drift_of(snap)
    gids = []
    rows = []
    for g in snap["games"]:
        if float(g["visits"]) >= MAX_VISITS:
            continue
        gids.append(g["id"])
        rows.append(game_features(g, drift))
    if not gids:
        return []
    probs = predict_probs(weights, rows)
    return picks_from_probs(probs, gids, weights, drift)


def load_weights():
    here = os.path.dirname(os.path.abspath(__file__))
    with open(os.path.join(here, "weights.json"), "r", encoding="utf-8") as fh:
        return json.load(fh)


def main(argv):
    weights = load_weights()
    if argv:
        in_paths = argv
        out_dir = "/tmp/radar_out"
    else:
        in_dir = "/input"
        if not os.path.isdir(in_dir):
            sys.stderr.write("no /input directory and no input paths given\n")
            return 2
        in_paths = sorted(
            os.path.join(in_dir, f)
            for f in os.listdir(in_dir)
            if f.endswith(".in")
        )
        out_dir = "/output"
    os.makedirs(out_dir, exist_ok=True)
    for path in in_paths:
        with open(path, "r", encoding="utf-8") as fh:
            snap = json.load(fh)
        ranked = rank_snapshot(snap, weights)
        cid = os.path.splitext(os.path.basename(path))[0]
        out_path = os.path.join(out_dir, cid + ".out")
        with open(out_path, "w", encoding="utf-8") as fh:
            fh.write(json.dumps({"ranked": ranked}) + "\n")
    return 0


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
