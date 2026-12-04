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

A breakout needs its daily visits to keep growing hard enough, for long
enough, to cover the gap to 100,000. The forecaster scores each eligible
game on:

- **Sustained exponential climb** — a log-linear fit to its 14 daily
  counts, with a spike day trimmed out. Real breakouts climb cleanly
  (high R²); one-day spikes that fade the next day do not.
- **Whether the climb can cover the gap** — the fitted level and slope
  against the growth rate the game would actually need ("required
  slope").
- **Staying power** — favorites rate and average session length, which
  show, noisily, whether growth persists instead of fizzling.

These signals feed a small gradient-boosted tree ensemble (150 trees,
15 leaves each, fitted on the kit's 12 public practice snapshots) whose
fitted weights live in `weights.json`. It outputs a breakout probability
per game.

**List length adapts to the week.** The number listed is the expected
number of breakouts (the sum of the probabilities, clamped to 3–10):
a quiet week gets a short list, a viral week a full one. When even the
three most likely games together look unlikely (probabilities summing
under 0.5), the week is most likely a no-breakout week and the answer is
the empty list — any pick in such a week scores 0.

## Results on the public examples

Leave-one-snapshot-out validation on the 12 practice snapshots (model
trained on 11, tested on the held-out one): mean checker score 0.70,
11 of 12 passing at the 0.4 bar, including all three no-breakout weeks
via the empty-list gate. The final model (trained on all 12) passes all
13 public examples locally, most with a perfect score, in ~0.1 s per case
(cap: 2 s).

## Files

- `main.py` — the entrypoint (Python 3.13, standard library only).
- `weights.json` — the fitted ensemble weights (one line of JSON).
- `LICENSE` — MIT.

## Run locally

```sh
python3 main.py examples/input/p01.in   # writes /output/p01.out
```
