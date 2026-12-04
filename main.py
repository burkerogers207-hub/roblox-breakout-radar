#!/usr/bin/env python3
"""Undervisited Radar: rank the next Roblox breakout.

Reads one snapshot ({"snapshot_date": ..., "games": [...]}) from the single
*.in file in /input/ (or from argv: main.py <input> <output>), and writes
{"ranked": [<game id>, ...]} to /output/<id>.out.

Model: per-game logistic regression over growth/retention features, gated by
a platform-drift check that returns an empty list on no-breakout weeks.
Stdlib only, deterministic, no network.
"""

import json
import math
import os
import sys

VISIT_CAP = 25000          # eligible games: visits < 25,000
TARGET_VISITS = 100000     # breakout bar
DRIFT_GATE = 0.93          # below this, the week has no breakouts: rank nothing
P_THRESHOLD = 0.15         # only games with p above this are ranked
MAX_RANKED = 10

INTERCEPT = -5.108337666274669

# Feature order (see README for definitions):
# log_level, log_req, slope, slope2, log_rr, fav, sess, slope*fav,
# slope*sess, slope*old, fading, age_old, young, young*log_level, spike, drift
WEIGHTS = [
    0.7819655125763797, -0.7485411923305587, 0.26953329819801647,
    -0.15562781003034534, 0.6900326470892898, 0.36863365662536607,
    0.2446964889535961, 0.2297394040640396, 0.10527209097193603,
    -0.5117332435102897, -0.010102119930970406, 0.13489967914138298,
    -0.03232193760995911, 0.06713769925729804, -0.22074879368199288,
    0.5743936026875066,
]
MEANS = [
    4.625309385865991, 3.420475389547828, -0.0017349573526507535,
    0.015381815115079233, -0.047265889226749125, 0.05078885745850984,
    13.410580645161302, 0.00035953031254792433, 2.1652560131543648e-05,
    -0.002828818712550404, 0.09548387096774194, 0.4344086021505376,
    0.09548387096774194, 0.5513676559400619, 0.04, 1.0983801734935044,
]
SDS = [
    1.5332718870766702, 1.561912389614295, 0.12401131012155188,
    0.04218426800818816, 0.3585520801324035, 0.025647939545651966,
    6.651694576430878, 0.06890149689436567, 0.09476899459513274,
    0.0765791893534915, 0.29388212152623117, 0.4956790983369784,
    0.29388212152623383, 1.7281458809491455, 0.195959179422654,
    0.22976867573874882,
]


def mean(values):
    return sum(values) / len(values) if values else 0.0


def log_slope(values):
    """Ordinary least-squares slope of log(max(x, 0) + 1) on t = 0, 1, 2, ..."""
    n = len(values)
    if n < 2:
        return 0.0
    ys = [math.log(max(x, 0) + 1) for x in values]
    t_mean = (n - 1) / 2.0
    y_mean = sum(ys) / n
    num = sum((t - t_mean) * (y - y_mean) for t, y in enumerate(ys))
    den = sum((t - t_mean) ** 2 for t in range(n))
    return num / den if den else 0.0


def active_days(game):
    """Daily visits since release: drop leading zeros before release.

    A game released today (age 0) has no active days yet, so return [].
    """
    d = game.get("daily_visits") or []
    age = game.get("days_since_release", 0)
    if age <= 0:
        return []
    if age < len(d):
        return d[-age:]
    return list(d)


def platform_drift(games):
    """(mean of last 3 days' totals) / (mean of first 3 days' totals),
    totals summed over established games (visits >= 25,000)."""
    established = [g for g in games if g.get("visits", 0) >= VISIT_CAP]
    if not established:
        return 1.0
    width = max(len(g.get("daily_visits") or []) for g in established)
    if width == 0:
        return 1.0
    totals = []
    for i in range(width):
        total = 0
        for g in established:
            d = g.get("daily_visits") or []
            if i < len(d):
                total += d[i]
        totals.append(total)
    first = mean(totals[:3])
    last = mean(totals[-3:])
    if first <= 0:
        return 1.0
    return last / first


def breakout_probability(game, drift):
    """Logistic-regression breakout probability for one eligible game."""
    act = active_days(game)
    n = len(act)
    visits = game.get("visits", 0)
    fav = game.get("favorites", 0)
    sess = game.get("avg_session_min", 0.0)
    age = game.get("days_since_release", 0)

    level3 = mean(act[-3:]) if act else 0.0

    # Spike (jump) test: flat history, then a 4x+ jump in the last 3 days.
    spike = False
    if n >= 6:
        w1 = mean(act[-3:])
        w0 = mean(act[-6:-3])
        spike = w1 > 4 * max(w0, 1)

    if spike:
        core = act[:-3]
        level = mean(core[-3:]) if len(core) >= 3 else mean(core)
        slope = log_slope(core[-7:])
        if len(core) >= 6:
            rr = mean(core[-3:]) / max(mean(core[-6:-3]), 1)
        else:
            rr = 1.0
    else:
        level = level3
        slope = log_slope(act[-7:])
        if n >= 6:
            rr = mean(act[-3:]) / max(mean(act[-6:-3]), 1)
        else:
            rr = 1.0

    need = TARGET_VISITS - visits
    log_level = math.log(max(level, 1))
    log_req = math.log(max(need, 1) / max(30 * level, 1))
    log_rr = math.log(max(rr, 0.05))
    fav_rate = min(fav / max(visits, 1), 0.10)
    sess_c = min(sess, 25.0)
    age_old = 1.0 if age > 40 else 0.0
    young = 1.0 if age <= 3 else 0.0
    fading = 1.0 if rr < 0.7 else 0.0

    features = [
        log_level,
        log_req,
        slope,
        slope * slope,
        log_rr,
        fav_rate,
        sess_c,
        slope * fav_rate * 10,
        slope * (sess_c / 20),
        slope * age_old,
        fading,
        age_old,
        young,
        young * log_level,
        1.0 if spike else 0.0,
        drift,
    ]

    z = INTERCEPT
    for w, m, s, x in zip(WEIGHTS, MEANS, SDS, features):
        z += w * (x - m) / s
    if z >= 0:
        return 1.0 / (1.0 + math.exp(-z))
    ez = math.exp(z)
    return ez / (1.0 + ez)


def rank_snapshot(snapshot):
    games = snapshot.get("games") or []
    drift = platform_drift(games)
    if drift < DRIFT_GATE:
        return []
    scored = []
    for game in games:
        if game.get("visits", 0) >= VISIT_CAP:
            continue
        p = breakout_probability(game, drift)
        if p > P_THRESHOLD:
            scored.append((-p, str(game["id"])))
    scored.sort()
    return [gid for _, gid in scored[:MAX_RANKED]]


def find_input():
    """Locate the single *.in file in /input/; return (path, case id)."""
    try:
        names = os.listdir("/input")
    except FileNotFoundError:
        raise SystemExit("no /input/ directory found")
    candidates = sorted(name for name in names if name.endswith(".in"))
    if len(candidates) != 1:
        raise SystemExit(
            "expected exactly one *.in file in /input/, found %d" % len(candidates)
        )
    name = candidates[0]
    return os.path.join("/input", name), name[:-3]


def main(argv):
    if len(argv) == 3:
        in_path, out_path = argv[1], argv[2]
    elif len(argv) == 1:
        in_path, case_id = find_input()
        out_path = os.path.join("/output", case_id + ".out")
    else:
        raise SystemExit("usage: main.py [<input> <output>]")

    with open(in_path, "r", encoding="utf-8") as fh:
        snapshot = json.load(fh)

    ranked = rank_snapshot(snapshot)

    out_dir = os.path.dirname(out_path)
    if out_dir:
        os.makedirs(out_dir, exist_ok=True)
    with open(out_path, "w", encoding="utf-8") as fh:
        fh.write(json.dumps({"ranked": ranked}, separators=(",", ":")) + "\n")
    return 0


if __name__ == "__main__":
    sys.exit(main(sys.argv))
