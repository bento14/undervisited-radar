# Undervisited Radar

[![Make.fun bounty](https://make.fun/bounty/u-janzen-madsen-2-undervisited-radar-rank-the-next-3384a9d4/badge)](https://make.fun/bounty/u-janzen-madsen-2-undervisited-radar-rank-the-next-3384a9d4)
[![Make.fun bounty](https://make.fun/bounty/u-janzen-madsen-2-undervisited-radar-rank-the-next-3384a9d4/badge)](https://make.fun/bounty/u-janzen-madsen-2-undervisited-radar-rank-the-next-3384a9d4)
[![Make.fun bounty](https://make.fun/bounty/u-janzen-madsen-2-undervisited-radar-rank-the-next-3384a9d4/badge)](https://make.fun/bounty/u-janzen-madsen-2-undervisited-radar-rank-the-next-3384a9d4)

Rank the next Roblox breakout: given one snapshot of game records, list the
(at most 10) eligible games — under 25,000 total visits — likeliest to pass
100,000 visits within the 30 days after the snapshot, likeliest first.

## How it works

`main.py` is a stdlib-only program. For every game it computes 28 features
from the daily-visits history and the game's totals:

- level and momentum: log visits, last-day / last-3 / last-7 / overall means,
  OLS slopes of log daily visits over 14, 7 and 4 days, R² of the fits, a
  trimmed slope (biggest day dropped), and the fitted log level now;
- headroom: distance to 100,000 visits, a 30-day projection from the fitted
  log line (slope clipped to [-0.05, 0.3]), the slope the game would need to
  close the gap, and the gap between the two;
- staying power: favorites share, log favorites, average session length,
  days since release;
- shape: share of active days, spike ratio, last-3 vs first-3 growth,
  variability, share of rising days;
- platform drift: log of total daily visits on the last day vs the first
  day, across all games in the snapshot.

A gradient-boosted tree ensemble (150 trees, 15 leaves, fitted offline on
the kit's 12 practice snapshots) turns the features into a breakout
probability per game. Picks are ranked by probability; the number of picks
is the rounded expected number of breakouts, clamped to 3–10. Two gates
return an empty list: the platform drift below 0.07 (a shrinking week looks
like a no-breakout week) or the top-3 probabilities summing below 0.15.

## Files

- `main.py` — the entry, stdlib only (`json`, `math`, `os`, `sys`, `bisect`).
  Reads `/input/<id>.in`, writes `{"ranked": [...]}` to `/output/<id>.out`.
  Deterministic, no randomness, ~0.1 s per case.
- `weights.json` — the fitted ensemble (150 trees) plus the gate thresholds.
- `LICENSE` — MIT.

## Validation (local, kit's 12 practice snapshots + tiny example)

- Leave-one-snapshot-out: mean checker score 0.678, 11/12 passing at the
  0.4 bar (weakest p01, 0.30).
- Final model on all 13 public examples: 13/13 pass, mean score 0.964
  (ex1 1.000, p01–p02 0.765, p03–p09 1.000, p10–p12 1.000 on empty lists).
- Byte-identical output across two full runs; max 0.102 s per case
  (cap 2 s).
