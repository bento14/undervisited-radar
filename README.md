[![make.fun](https://make.fun/bounty/u-janzen-madsen-2-undervisited-radar-rank-the-next-3384a9d4/badge.svg)](https://make.fun/bounty/u-janzen-madsen-2-undervisited-radar-rank-the-next-3384a9d4)
[![make.fun](https://make.fun/bounty/u-janzen-madsen-2-undervisited-radar-rank-the-next-3384a9d4/badge-live.svg)](https://make.fun/bounty/u-janzen-madsen-2-undervisited-radar-rank-the-next-3384a9d4)
[![make.fun](https://make.fun/bounty/u-janzen-madsen-2-undervisited-radar-rank-the-next-3384a9d4/badge-prize.svg)](https://make.fun/bounty/u-janzen-madsen-2-undervisited-radar-rank-the-next-3384a9d4)

# Undervisited Radar

Entry for the [make.fun bounty "Undervisited Radar: Rank the Next Roblox Breakout"](https://make.fun/bounty/u-janzen-madsen-2-undervisited-radar-rank-the-next-3384a9d4) ($500).

The program reads one snapshot of Roblox game records from `/input/<id>.in`
and writes a ranked list of at most 10 eligible game ids (under 25,000
visits) to `/output/<id>.out` — the games it expects to pass 100,000 visits
within the 30 days after the snapshot, likeliest first.

## How it works

A breakout is a race: can a game's daily visits, growing the way they have
been, add up to the gap to 100,000 before 30 days run out? The forecaster
scores each eligible game on:

- **Momentum** — a log-linear trend through its 14 daily counts, with a
  lone spike day trimmed out (spikes fade and do not carry a game to
  100k), and the fitted daily level that trend implies.
- **Headroom** — whether that trend, projected forward, can actually
  close the gap: the growth rate the game shows against the rate it
  would need.
- **Staying power** — favorites rate and average session length, plus
  how steady the climb is (R², recent slope, rising streaks).

These signals feed a small gradient-boosted tree ensemble (80 trees,
depth 4, fitted on the kit's 12 public practice snapshots) whose fitted
weights live in `weights.json`. It outputs a breakout probability per
game. The per-game model deliberately uses no platform-wide drift
feature: in a low-drift week the platform signal would suppress every
game at once, including real breakouts.

**List length adapts to the week.** The number listed is the expected
number of breakouts (the sum of the probabilities, clamped to 2–10):
a quiet week gets a short list, a viral week a full one.

**Dead weeks get the empty list.** A week where nothing breaks out is
called out by a separate rule, not by the probabilities: a "mature
strong" game — ten or more days of history, a steady climb (slope
≥ 0.08, R² ≥ 0.7) whose projection already covers the gap. Every
breakout week in the practice set has at least two; every dead week
has none. Young launches with two or three days of steep history do
not count — a slope fitted on two days is noise. Any pick in a dead
week scores 0, so answering empty there is worth real points.

## Results on the public examples

Leave-one-snapshot-out validation on the 12 practice snapshots (model
trained on 11, tested on the held-out one): mean checker score 0.728,
11 of 12 passing at the 0.4 bar, weakest snapshot 0.39 — including all
three no-breakout weeks via the empty-list rule. The final model
(trained on all 12) passes all 13 public examples with the kit's own
checker, mean score 0.929, in ~0.03 s per case (cap: 2 s), and is
deterministic (byte-identical outputs across runs).

The weights file is small on purpose: 80 trees with binned thresholds
and rounded values, 48,609 bytes — about a quarter of the size of the
previous version's weights — so the entry also wins ties, which are
broken by compressed repository size.

## Files

- `main.py` — the entrypoint (Python 3.13, standard library only).
- `weights.json` — the fitted ensemble weights (one line of JSON).
- `LICENSE` — MIT.

## Run locally

```sh
python3 main.py examples/input/p01.in   # writes /output/p01.out
```
