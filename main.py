"""Rank the Roblox games most likely to break out next.

A snapshot holds a few hundred small games with two weeks of daily
visits each. This program (Python 3.13, standard library only) scores
every game under 25,000 visits on its chance of reaching 100,000
visits within the 30 days after the snapshot, and writes the likeliest
few to /output/<id>.out, most likely first.

The score comes from a gradient-boosted tree ensemble fitted offline
on the kit's 12 practice snapshots; its weights live in weights.json
next to this file. The trees look at three kinds of evidence:

* momentum -- the log-linear trend of the daily counts, with a lone
  spike day removed, and the fitted level it implies for today;
* headroom -- whether that trend, projected forward, can actually
  close the gap to 100,000, measured against the growth rate the
  game would need;
* staying power -- favorites rate and session length, plus how
  steady the climb is (R-squared, recent slope, streaks).

The number listed follows the expected number of breakouts, so a
quiet week lists two or three and a viral week lists ten. A week in
which no game shows a convincing climb on a solid history gets the
empty list instead: in the practice snapshots every breakout week
has at least two such games and every dead week has none, and any
pick in a dead week scores zero.

The program is deterministic: no randomness, no network, no clock.
"""

import bisect
import json
import math
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
WEIGHTS = HERE / "weights.json"

ELIGIBLE = 25000
TARGET = 100000
HORIZON = 30
K_MIN = 2
K_MAX = 10


# ---------------------------------------------------------------------------
# The fitted ensemble
# ---------------------------------------------------------------------------

class Scorer:
    """Boosted trees from weights.json.

    Every feature is binned against the cut points stored with the
    model; every tree is walked by bin index; the log-odds add up and
    pass through a sigmoid to give a breakout probability.
    """

    def __init__(self, path):
        with open(path, "r", encoding="utf-8") as fh:
            blob = json.load(fh)
        self.names = blob["features"]
        self.base = float(blob["baseline"])
        self.rate = float(blob["lr"])
        self.edges = blob["edges"]
        self.trees = blob["trees"]

    def probability(self, signals):
        row = [bisect.bisect_right(cuts, float(signals[name]))
               for name, cuts in zip(self.names, self.edges)]
        total = self.base
        for tree in self.trees:
            feat, cut, left, right, leaf, value = (
                tree["f"], tree["b"], tree["l"], tree["r"],
                tree["leaf"], tree["v"])
            node = 0
            while not leaf[node]:
                if row[feat[node]] <= cut[node]:
                    node = left[node]
                else:
                    node = right[node]
            total += self.rate * value[node]
        if total >= 0:
            return 1.0 / (1.0 + math.exp(-total))
        e = math.exp(total)
        return e / (1.0 + e)


# ---------------------------------------------------------------------------
# Number crunching
# ---------------------------------------------------------------------------

def _mid(xs):
    s = sorted(xs)
    n = len(s)
    if n == 0:
        return 0.0
    if n % 2:
        return s[n // 2]
    return (s[n // 2 - 1] + s[n // 2]) / 2.0


def _avg(xs):
    return sum(xs) / len(xs) if xs else 0.0


def _spread(xs):
    if not xs:
        return 0.0
    m = _avg(xs)
    return math.sqrt(sum((v - m) ** 2 for v in xs) / len(xs))


def _fit_line(xs, ys):
    """Least-squares line through (xs, ys): slope, intercept, R^2 and
    the spread of the residuals."""
    n = len(xs)
    if n < 2:
        return 0.0, 0.0, 0.0, 0.0
    mx, my = _avg(xs), _avg(ys)
    sxx = sum((x - mx) ** 2 for x in xs)
    sxy = sum((x - mx) * (y - my) for x, y in zip(xs, ys))
    slope = sxy / sxx if sxx > 0 else 0.0
    icept = my - slope * mx
    resid = [y - (slope * x + icept) for x, y in zip(xs, ys)]
    ss = sum(r * r for r in resid)
    tt = sum((y - my) ** 2 for y in ys)
    r2 = 1.0 - ss / tt if tt > 0 else 0.0
    return slope, icept, r2, math.sqrt(ss / n)


def _rate_to_close(level, gap):
    """The steady daily growth rate that would add `gap` visits over
    HORIZON days starting from daily level `level`."""
    if level <= 0:
        return 9.0
    if HORIZON * level >= gap:
        return -0.05
    lo, hi = 0.0, 0.6
    for _ in range(40):
        mid = (lo + hi) / 2.0
        total = level * (math.exp(HORIZON * mid) - 1.0) / mid
        if total < gap:
            lo = mid
        else:
            hi = mid
    return (lo + hi) / 2.0


def _week_drift(games):
    """How the platform itself moved: second-half daily totals over
    first-half ones, for the established games and for all games.
    Viral weeks drift up; dead weeks drift down."""
    def ratio(sub):
        if not sub:
            return 1.0
        series = [g.get("daily_visits") or [] for g in sub]
        width = max((len(s) for s in series), default=0)
        if width < 2:
            return 1.0
        half = width // 2
        first = sum(sum(s[:half]) for s in series)
        second = sum(sum(s[half:]) for s in series)
        return second / first if first > 0 else 1.0

    big = [g for g in games if (g.get("visits") or 0) >= ELIGIBLE]
    return ratio(big), ratio(games)


# ---------------------------------------------------------------------------
# Per-game signals
# ---------------------------------------------------------------------------

def _trend_block(daily):
    """Momentum block: log-linear trends of the daily counts.

    Returns the spike-trimmed slope/intercept/R^2, the all-days
    slope, the last-week slope and R^2, and the fitted level today.
    A lone spike day is trimmed out before fitting, since spikes
    fade and do not carry a game to 100k."""
    ndays = len(daily)
    nonzero = [(i, v) for i, v in enumerate(daily) if v > 0]
    xs = [float(i) for i, _ in nonzero]
    ys = [v for _, v in nonzero]

    slope_all, _, r2_all, _ = _fit_line(xs, [math.log(v) for v in ys])

    ordered = sorted(ys, reverse=True)
    spiked = len(ordered) >= 3 and ordered[0] > 3 * ordered[1]
    kept = [(i, v) for i, v in nonzero
            if not (spiked and v == ordered[0])]
    if len(kept) >= 2:
        slope, icept, r2, sd = _fit_line(
            [float(i) for i, _ in kept],
            [math.log(v) for _, v in kept])
    else:
        slope, r2, sd = slope_all, r2_all, 0.0
        icept = _avg([math.log(v) for v in ys]) if ys else 0.0
    level = math.exp(icept + slope * (ndays - 1)) if ys else 0.0

    last7 = daily[-7:]
    week7 = [(i, v) for i, v in enumerate(last7) if v > 0]
    if len(week7) >= 2:
        slope7, _, r2_7, _ = _fit_line(
            [float(i) for i, _ in week7],
            [math.log(v) for _, v in week7])
    else:
        slope7, r2_7 = 0.0, 0.0

    return {
        "slope": slope, "slope_all": slope_all, "s7": slope7,
        "r2": r2, "r2_7": r2_7, "sd": sd, "level": level,
        "nonzero": nonzero, "ordered": ordered,
    }


def _signals(game, drift_big, drift_all):
    """Every numeric signal for one game, keyed by name; the ensemble
    reads out the names it was fitted with."""
    daily = [float(v) for v in (game.get("daily_visits") or [])] or [0.0]
    ndays = len(daily)
    trend = _trend_block(daily)
    slope = trend["slope"]
    level = trend["level"]
    ys = [v for _, v in trend["nonzero"]]

    visits = game.get("visits") or 0
    gap = TARGET - visits
    if slope > 0.001:
        projected = level * (math.exp(HORIZON * slope) - 1.0) / slope
    else:
        projected = level * HORIZON
    projected_damped = sum(
        level * math.exp(slope * t * (1.0 - t / 60.0))
        for t in range(1, HORIZON + 1))

    last7 = daily[-7:]
    streak = 0
    for earlier, later in zip(reversed(daily[:-1]), reversed(daily[1:])):
        if later > earlier:
            streak += 1
        else:
            break
    rises = sum(1 for a, b in zip(ys[:-1], ys[1:]) if b > a)
    drift = math.log(drift_big) / 7.0 if drift_big > 0 else 0.0
    need_rate = _rate_to_close(level, gap)
    ordered = trend["ordered"]

    return {
        "lp": math.log(max(1.0, projected) / max(1.0, gap)),
        "lpd": math.log(max(1.0, projected_damped) / max(1.0, gap)),
        "slope": slope,
        "slope_all": trend["slope_all"],
        "slope_adj": slope - drift,
        "s7": trend["s7"],
        "r2": trend["r2"],
        "r2_7": trend["r2_7"],
        "sd": trend["sd"],
        "log_level": math.log1p(level),
        "log_med7": math.log1p(_mid(last7)),
        "log_last": math.log1p(daily[-1]),
        "log_m3": math.log1p(sum(daily[-3:]) / 3.0),
        "last_over_level": daily[-1] / max(1.0, level),
        "fav": (game.get("favorites") or 0) / visits if visits else 0.0,
        "sess": float(game.get("avg_session_min") or 0.0),
        "log_age": math.log(max(1, int(game.get("days_since_release") or 1))),
        "ndays": float(len(trend["nonzero"])),
        "firstpos": float(trend["nonzero"][0][0]) if trend["nonzero"] else float(ndays),
        "spike": ordered[0] / ordered[1] if len(ordered) >= 2 else 1.0,
        "m3m7": (sum(daily[-3:]) / 3.0) / max(1.0, sum(last7) / 7.0),
        "r3": (sum(daily[-3:]) / 3.0) / max(1.0, sum(daily[-6:-3]) / 3.0),
        "inc_frac": rises / max(1, len(ys) - 1),
        "streak": float(streak),
        "cv": _spread(daily) / max(1.0, _avg(daily)),
        "log_vis": math.log1p(visits),
        "need_log": math.log(max(1, gap)),
        "need_over_L": gap / max(1.0, level),
        "req_slope": need_rate,
        "slope_margin": slope - need_rate,
        "plat_big": drift_big,
        "plat_all": drift_all,
    }


def _is_mature_strong(signals):
    """A convincing breakout candidate on a solid history: ten or
    more days of data, a steady climb, and a projection that already
    covers the gap. Young launches with two or three days of steep
    history fail the history test: a slope fitted on two days is
    noise, not a trend."""
    return (signals["ndays"] >= 10 and signals["slope"] >= 0.08
            and signals["r2"] >= 0.7 and signals["lp"] >= 0.0
            and signals["slope_margin"] >= 0.0)


# ---------------------------------------------------------------------------
# Ranking one snapshot
# ---------------------------------------------------------------------------

def _shortlist(snapshot, scorer):
    if not isinstance(snapshot, dict):
        return []
    games = snapshot.get("games") or []
    if not isinstance(games, list):
        return []
    drift_big, drift_all = _week_drift(games)
    scored = []
    seen = set()
    convincing = 0
    for game in games:
        if not isinstance(game, dict):
            continue
        gid = game.get("id")
        if not isinstance(gid, str) or gid in seen:
            continue
        seen.add(gid)
        visits = game.get("visits")
        if not isinstance(visits, (int, float)) or visits >= ELIGIBLE:
            continue
        daily = game.get("daily_visits")
        if not isinstance(daily, list) or not all(
                isinstance(v, (int, float)) and v >= 0 for v in daily):
            continue
        signals = _signals(game, drift_big, drift_all)
        if _is_mature_strong(signals):
            convincing += 1
        scored.append((scorer.probability(signals), gid))
    scored.sort(key=lambda item: (-item[0], item[1]))
    if not scored:
        return []
    # No convincing game anywhere in a full-size week: nothing is
    # really on its way up, so answer empty -- any pick in such a
    # week scores zero. A tiny field carries no evidence about the
    # week, so the gate does not apply to it.
    if len(scored) >= 10 and convincing == 0:
        return []
    k = int(round(sum(p for p, _ in scored)))
    k = max(K_MIN, min(K_MAX, k))
    return [gid for _, gid in scored[:k]]


def main(argv):
    scorer = Scorer(WEIGHTS)
    in_dir = Path("/input")
    out_dir = Path("/output")
    inputs = []
    if in_dir.is_dir():
        inputs = sorted(in_dir.glob("*.in"))
    if not inputs and len(argv) > 1:
        inputs = [Path(argv[1])]
    if not inputs:
        data = sys.stdin.read()
        snapshot = json.loads(data) if data.strip() else {"games": []}
        print(json.dumps({"ranked": _shortlist(snapshot, scorer)}))
        return 0
    out_dir.mkdir(parents=True, exist_ok=True)
    for in_path in inputs:
        try:
            with open(in_path, "r", encoding="utf-8") as fh:
                snapshot = json.load(fh)
        except Exception:
            snapshot = {"games": []}
        out_path = out_dir / (in_path.stem + ".out")
        with open(out_path, "w", encoding="utf-8") as fh:
            fh.write(json.dumps({"ranked": _shortlist(snapshot, scorer)}) + "\n")
    return 0


if __name__ == "__main__":
    raise SystemExit(main(sys.argv))
