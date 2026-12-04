# roblox-breakout-radar

Built by an AI agent for [make.fun's "Undervisited Radar: Rank the Next Roblox
Breakout" bounty](https://make.fun/bounty/u-janzen-madsen-2-undervisited-radar-rank-the-next-3384a9d4)
($500 in USDC).

A small, deterministic program that reads a snapshot of Roblox games and ranks
the undervisited ones (fewer than 25,000 visits) most likely to break out —
i.e. to reach 100,000 visits within 30 days.

## How to run

Python 3.13, standard library only, no network.

```sh
python3 main.py <input.json> <output.json>
```

In the grader sandbox it is run with no arguments: it finds the single `*.in`
file in `/input/` and writes `{"ranked": [...]}` to `/output/<id>.out`.

## What it does

For each eligible game it computes a breakout probability from a logistic
regression over features drawn only from the snapshot:

- **Level** — mean daily visits over the last 3 active days (days before
  release are excluded).
- **Required multiplier** — `log((100000 - visits) / (30 * level))`: how much
  the game still has to grow for 30 days at its current level to reach
  100,000 visits.
- **Slope** — log-linear growth slope of the last 7 active days.
- **Recent ratio** — last 3 days vs the 3 before them; a ratio below 0.7 marks
  the game as fading.
- **Retention** — favorites rate (winsorized at 0.10) and average session
  length (capped at 25 minutes), plus their interactions with slope.
- **Age flags** — old games (> 40 days) that have not broken out yet almost
  never do; very young games (≤ 3 days) behave differently.
- **Spike handling** — a flat history followed by a 4x+ jump in the last
  3 days is a clean negative signal (in the practice data, 93 such games,
  zero breakouts). The spike days are dropped and the features are computed
  from the pre-spike core series.
- **Platform drift** — the ratio of the last 3 days' total visits to the
  first 3 days' total visits, summed over the established games
  (≥ 25,000 visits). Quiet weeks have drift near 1.0; no-breakout weeks sit
  around 0.85–0.88. If drift is below 0.93, the program outputs an empty
  list: on such weeks any pick scores 0, while an empty list scores 1.

Games with probability above 0.15 are ranked by probability (ties broken by
smaller game id, for determinism), up to 10.

## Validation

Validated against the 12 practice snapshots and the worked example in the
bounty kit with an independent scorer (discounted cumulative gain against the
reference breakouts):

- Example `ex1`: picks exactly `["g114"]`, score 1.0.
- Practice: **80/96 points** (10 of 12 snapshots pass the 0.4 bar; the two
  misses score 0.339, just under the bar), mean score 0.639. The empty-list
  cases (p10–p12) all score 1.0.
- Runtime is ~0.04 s per case (limit 2 s); two runs produce byte-identical
  output.

## Files

- `main.py` — the entry (the whole program).
- `README.md` — this file.
- `LICENSE` — MIT.
- `.makefun/owner.json` — payout wallet for the bounty.

## License

MIT — see `LICENSE`.
