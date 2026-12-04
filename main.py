"""Undervisited Radar: rank the Roblox games most likely to break out.

Reads one snapshot (JSON) from /input/<id>.in and writes a ranked list of at
most 10 eligible game ids (visits < 25,000) to /output/<id>.out.

Approach
--------
A game breaks out when its visits reach 100,000 within 30 days, so the
forecaster must judge whether its recent daily visits will keep growing
hard enough, for long enough.  Three things separate the real breakouts in
the 12 public practice snapshots from the look-alikes:

* a clean, sustained exponential climb in daily visits (a log-linear fit
  with high R^2), not a single-day spike that fades the next day;
* a fitted level and slope that together can actually cover the gap to
  100,000 visits (the "required slope" feature);
* staying power, shown noisily by the favorites rate and session length.

Those signals are combined by a small gradient-boosted tree ensemble
(150 trees, 15 leaves each) fitted on the 12 practice snapshots.  Its
fitted weights live in weights.json next to this file and are read at
run time; this file contains no learned constants beyond the decision
rules below.  The ensemble outputs a breakout probability per game.

How many games to list depends on the week.  In a quiet week only a
couple of games break out, so listing ten dilutes the score; in a viral
week ten is right.  The list length is therefore the expected number of
breakouts (the sum of the probabilities, clamped to 3..10).  When even
the three most likely games together look unlikely (their probabilities
sum to under 0.5), the week is most likely a no-breakout week and the
answer is the empty list -- any pick in such a week scores 0.

The program is deterministic: no randomness, no network, no clock.
"""

import json
import math
import os
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
WEIGHTS_PATH = HERE / "weights.json"
ELIGIBLE_MAX_VISITS = 25000
TARGET_VISITS = 100000
FORECAST_DAYS = 30
EMPTY_GATE = 0.5


def _median(values):
    ordered = sorted(values)
    n = len(ordered)
    if n == 0:
        return 0.0
    mid = n // 2
    if n % 2:
        return float(ordered[mid])
    return (ordered[mid - 1] + ordered[mid]) / 2.0


def _mean(values):
    return sum(values) / len(values) if values else 0.0


def _std(values):
    if not values:
        return 0.0
    m = _mean(values)
    return math.sqrt(sum((v - m) ** 2 for v in values) / len(values))


def _ranks(values):
    order = sorted(range(len(values)), key=lambda i: values[i])
    ranks = [0.0] * len(values)
    i = 0
    while i < len(values):
        j = i
        while j + 1 < len(values) and values[order[j + 1]] == values[order[i]]:
            j += 1
        avg = (i + j) / 2.0 + 1.0
        for k in range(i, j + 1):
            ranks[order[k]] = avg
        i = j + 1
    return ranks


def _spearman(xs, ys):
    if len(xs) < 3:
        return 0.0
    rx, ry = _ranks(list(xs)), _ranks(list(ys))
    mx, my = _mean(rx), _mean(ry)
    num = sum((a - mx) * (b - my) for a, b in zip(rx, ry))
    den = math.sqrt(
        sum((a - mx) ** 2 for a in rx) * sum((b - my) ** 2 for b in ry)
    )
    return num / den if den > 0 else 0.0


def _log_linfit(xs, ys):
    """Least-squares fit of y ~ slope * x + intercept; returns slope,
    intercept, R^2 and residual standard deviation."""
    n = len(xs)
    if n < 2:
        return 0.0, 0.0, 0.0, 0.0
    mx, my = _mean(xs), _mean(ys)
    sxx = sum((x - mx) ** 2 for x in xs)
    sxy = sum((x - mx) * (y - my) for x, y in zip(xs, ys))
    slope = sxy / sxx if sxx > 0 else 0.0
    inter = my - slope * mx
    resid = [y - (slope * x + inter) for x, y in zip(xs, ys)]
    ss = sum(r * r for r in resid)
    tt = sum((y - my) ** 2 for y in ys)
    r2 = 1.0 - ss / tt if tt > 0 else 0.0
    return slope, inter, r2, math.sqrt(ss / n)


def _required_slope(level, need):
    """Growth rate r such that level * (exp(30r) - 1) / r == need."""
    if level <= 0:
        return 9.0
    if FORECAST_DAYS * level >= need:
        return -0.05
    lo, hi = 0.0, 0.6
    for _ in range(40):
        mid = (lo + hi) / 2.0
        total = level * (math.exp(FORECAST_DAYS * mid) - 1.0) / mid
        if total < need:
            lo = mid
        else:
            hi = mid
    return (lo + hi) / 2.0


def game_features(game, plat_big, plat_all):
    daily = [float(v) for v in game.get("daily_visits") or []]
    if not daily:
        daily = [0.0]
    ndays = len(daily)
    pos = [(i, v) for i, v in enumerate(daily) if v > 0]
    idx = [float(i) for i, _ in pos]
    vals = [v for _, v in pos]
    s_all, inter_all, r2_all, sd_all = _log_linfit(
        idx, [math.log(v) for v in vals]
    )
    ordered = sorted(vals, reverse=True)
    drop_max = len(ordered) >= 3 and ordered[0] > 3 * ordered[1]
    trimmed = [(i, v) for i, v in pos if not (drop_max and v == ordered[0])]
    if len(trimmed) >= 2:
        s_tr, inter_tr, r2_tr, sd_tr = _log_linfit(
            [float(i) for i, _ in trimmed],
            [math.log(v) for _, v in trimmed],
        )
    else:
        s_tr, inter_tr, r2_tr, sd_tr = s_all, inter_all, r2_all, sd_all
    spear = _spearman(idx, vals)
    level_fit = math.exp(inter_tr + s_tr * (ndays - 1))
    visits = game.get("visits") or 0
    need = TARGET_VISITS - visits
    req = _required_slope(level_fit, need)
    recent = [(i, v) for i, v in pos if i >= ndays - 7]
    if len(recent) >= 2:
        s7, _, _, _ = _log_linfit(
            [float(i) for i, _ in recent],
            [math.log(v) for _, v in recent],
        )
    else:
        s7 = 0.0
    increases = sum(1 for a, b in zip(vals[:-1], vals[1:]) if b > a)
    last7 = daily[-7:]
    last3 = daily[-3:]
    prev3 = daily[-6:-3] or daily[:3]
    favorites = game.get("favorites") or 0
    fav_rate = favorites / visits if visits else 0.0
    return {
        "logLfit": math.log1p(level_fit),
        "logmed7": math.log1p(_median(last7)),
        "logm3": math.log1p(_mean(last3)),
        "loglast": math.log1p(daily[-1]),
        "s": s_tr,
        "s_all": s_all,
        "s7": s7,
        "r2": r2_tr,
        "sd": sd_tr,
        "spear": spear,
        "fav": fav_rate,
        "sess": float(game.get("avg_session_min") or 0.0),
        "logage": math.log(max(1, int(game.get("days_since_release") or 1))),
        "age": int(game.get("days_since_release") or 1),
        "ndays": len(pos),
        "firstpos": pos[0][0] if pos else ndays,
        "need_log": math.log(max(1, need)),
        "need_over_L": need / max(1.0, level_fit),
        "req_slope": req,
        "slope_margin": s_tr - req,
        "spike": ordered[0] / max(1.0, ordered[1]) if len(ordered) >= 2 else 1.0,
        "r3": _mean(last3) / max(1.0, _mean(prev3)),
        "m3m7": _mean(last3) / max(1.0, _mean(last7)),
        "plat_big": plat_big,
        "plat_all": plat_all,
        "logvis": math.log1p(visits),
        "inc_frac": increases / max(1, len(vals) - 1),
        "cv": _std(daily) / max(1.0, _mean(daily)),
    }


class Ensemble:
    """Tiny gradient-boosted-tree scorer loaded from weights.json."""

    def __init__(self, path):
        with open(path, "r", encoding="utf-8") as fh:
            blob = json.load(fh)
        self.names = blob["features"]
        self.baseline = float(blob["baseline"])
        self.trees = blob["trees"]
        for tree in self.trees:
            keys = ("f", "t", "l", "r", "leaf", "v")
            if not all(k in tree for k in keys):
                raise ValueError("weights.json: malformed tree")
            if not (len(tree["f"]) == len(tree["t"]) == len(tree["l"])
                    == len(tree["r"]) == len(tree["leaf"]) == len(tree["v"])):
                raise ValueError("weights.json: tree arrays differ in length")

    def _tree_value(self, tree, row):
        feat, thr, left, right, leaf, value = (
            tree["f"], tree["t"], tree["l"], tree["r"], tree["leaf"], tree["v"],
        )
        node = 0
        while not leaf[node]:
            node = left[node] if row[feat[node]] <= thr[node] else right[node]
        return value[node]

    def probability(self, features):
        row = [float(features[name]) for name in self.names]
        raw = self.baseline
        for tree in self.trees:
            raw += self._tree_value(tree, row)
        if raw >= 0:
            return 1.0 / (1.0 + math.exp(-raw))
        exp_raw = math.exp(raw)
        return exp_raw / (1.0 + exp_raw)


def platform_ratios(games):
    """Week drift from the platform's own daily totals: second half of
    the window over the first half, for the established games (which
    cannot break out) and for all games."""
    if not games:
        return 1.0, 1.0

    def ratio(subset):
        if not subset:
            return 1.0
        series = [g.get("daily_visits") or [] for g in subset]
        n = max((len(s) for s in series), default=0)
        if n < 2:
            return 1.0
        half = n // 2
        first = sum(sum(s[:half]) for s in series)
        second = sum(sum(s[half:]) for s in series)
        return second / first if first > 0 else 1.0

    big = [g for g in games if (g.get("visits") or 0) >= ELIGIBLE_MAX_VISITS]
    return ratio(big), ratio(games)


def rank_snapshot(snapshot, ensemble):
    if not isinstance(snapshot, dict):
        return []
    games = snapshot.get("games") or []
    if not isinstance(games, list):
        return []
    plat_big, plat_all = platform_ratios(games)
    scored = []
    seen_ids = set()
    for game in games:
        if not isinstance(game, dict):
            continue
        gid = game.get("id")
        if not isinstance(gid, str) or gid in seen_ids:
            continue
        seen_ids.add(gid)
        visits = game.get("visits")
        if not isinstance(visits, (int, float)) or visits >= ELIGIBLE_MAX_VISITS:
            continue
        daily = game.get("daily_visits")
        if not isinstance(daily, list) or not all(
            isinstance(v, (int, float)) and v >= 0 for v in daily
        ):
            continue
        feats = game_features(game, plat_big, plat_all)
        scored.append((ensemble.probability(feats), gid))
    scored.sort(key=lambda item: (-item[0], item[1]))
    if not scored:
        return []
    # A tiny field carries no evidence about the week, so the
    # no-breakout gate only applies to a full-size snapshot.
    if len(scored) >= 10:
        top3 = sum(p for p, _ in scored[:3])
        if top3 < EMPTY_GATE:
            return []
    expected = sum(p for p, _ in scored)
    k = int(round(expected))
    k = max(3, min(10, k))
    return [gid for _, gid in scored[:k]]


def main(argv):
    ensemble = Ensemble(WEIGHTS_PATH)
    in_dir = Path("/input")
    out_dir = Path("/output")
    inputs = []
    if in_dir.is_dir():
        inputs = sorted(in_dir.glob("*.in"))
    if not inputs and len(argv) > 1:
        inputs = [Path(argv[1])]
    if not inputs:
        # No mounted case: read a snapshot from stdin and answer on stdout.
        data = sys.stdin.read()
        snapshot = json.loads(data) if data.strip() else {"games": []}
        print(json.dumps({"ranked": rank_snapshot(snapshot, ensemble)}))
        return 0
    out_dir.mkdir(parents=True, exist_ok=True)
    for in_path in inputs:
        try:
            with open(in_path, "r", encoding="utf-8") as fh:
                snapshot = json.load(fh)
        except Exception:
            snapshot = {"games": []}
        ranked = rank_snapshot(snapshot, ensemble)
        out_path = out_dir / (in_path.stem + ".out")
        with open(out_path, "w", encoding="utf-8") as fh:
            fh.write(json.dumps({"ranked": ranked}) + "\n")
    return 0


if __name__ == "__main__":
    raise SystemExit(main(sys.argv))
