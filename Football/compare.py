"""Compare the Elo variants and the market on identical games, by season and period.

Follows docs/MODEL_COMPARISON.md. From the repo root:
    python Football/compare.py --data Football/res/games.csv
Writes Football/results/comparison.json and prints the decision.
"""

import argparse
import json
import random
from datetime import date, datetime, timezone
from pathlib import Path

from backtest import log_loss, market_home_probability
from data import Game, load_games
from model import VARIANTS, Elo, replay
from qb import not_usual_games

ROOT = Path(__file__).resolve().parent
PERIODS = {"development": (2006, 2019), "holdout": (2020, 2025), "live": (2026, 2100)}
CANDIDATES = ("margin", "rest", "margin_rest")
RESAMPLES = 2000
SEED = 20261207


def score(rows: list[dict[str, object]], key: str) -> dict[str, float]:
    n = len(rows)
    won = [r["home_won"] for r in rows]
    p = [float(r[key]) for r in rows]
    return {
        "log_loss": sum(log_loss(pi, w) for pi, w in zip(p, won)) / n,
        "brier": sum((pi - w) ** 2 for pi, w in zip(p, won)) / n,
        "accuracy": sum((pi >= 0.5) == w for pi, w in zip(p, won)) / n,
    }


def bootstrap(rows: list[dict[str, object]], key: str, rng: random.Random) -> list[float]:
    """95% interval of mean log-loss(key) − mean log-loss(baseline), resampling whole season-weeks."""
    weeks: dict[str, list[float]] = {}
    for r in rows:
        diff = log_loss(float(r[key]), bool(r["home_won"])) - log_loss(float(r["baseline"]), bool(r["home_won"]))
        weeks.setdefault(str(r["week"]), []).append(diff)
    blocks = list(weeks.values())
    means = []
    for _ in range(RESAMPLES):
        total = count = 0
        for _ in blocks:
            block = blocks[rng.randrange(len(blocks))]
            total += sum(block)
            count += len(block)
        means.append(total / count)
    means.sort()
    return [means[int(0.025 * RESAMPLES)], means[int(0.975 * RESAMPLES) - 1]]


def build(games: list[Game]) -> dict[str, object]:
    probs: dict[str, dict[str, float]] = {}
    for name, settings in VARIANTS.items():
        probs[name] = {game.game_id: p for game, p in replay(games, Elo(settings))}
    not_usual = not_usual_games(games)
    rows: list[dict[str, object]] = []
    for game in games:
        market = market_home_probability(game)
        if game.home_score == game.away_score or market is None or game.season < 2006:
            continue
        rows.append({"game_id": game.game_id, "season": game.season, "week": game.game_id[:7],
                     "home_won": game.home_score > game.away_score, "market": market,
                     "qb_not_usual": game.game_id in not_usual, **{name: probs[name][game.game_id] for name in VARIANTS}})
    rng = random.Random(SEED)
    keys = list(VARIANTS) + ["market"]

    def block(subset: list[dict[str, object]], intervals: bool) -> dict[str, object]:
        out: dict[str, object] = {"games": len(subset), "scores": {k: score(subset, k) for k in keys}}
        if intervals:
            out["vs_baseline_log_loss_95"] = {k: bootstrap(subset, k, rng) for k in CANDIDATES}
        return out

    seasons = sorted({r["season"] for r in rows})
    periods = {}
    for name, (first, last) in PERIODS.items():
        subset = [r for r in rows if first <= r["season"] <= last]
        if subset:
            periods[name] = {"seasons": [min(r["season"] for r in subset), max(r["season"] for r in subset)], **block(subset, True)}

    if "development" not in periods or "holdout" not in periods:
        return {"periods": periods, "decision": None, "note": "Not enough seasons with odds to compare."}
    dev, hold = periods["development"]["scores"], periods["holdout"]["scores"]
    pick = min(CANDIDATES, key=lambda k: dev[k]["log_loss"])
    passes = hold[pick]["log_loss"] < hold["baseline"]["log_loss"] and hold[pick]["brier"] < hold["baseline"]["brier"]
    qb = {}
    for label, flag in (("not_usual_qb", True), ("usual_qb", False)):
        subset = [r for r in rows if r["qb_not_usual"] == flag and r["season"] >= 2020]
        qb[label] = {"games": len(subset), "scores": {k: score(subset, k) for k in ("baseline", pick, "market")}}
    return {
        "rule": "docs/MODEL_COMPARISON.md",
        "variants": {name: s.describe() for name, s in VARIANTS.items()},
        "periods": periods,
        "seasons": {str(s): block([r for r in rows if r["season"] == s], False) for s in seasons},
        "decision": {"candidate": pick, "holdout_passes": passes, "site_variant": pick if passes else "baseline"},
        "qb_not_usual_2020_on": qb,
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", type=Path, default=ROOT / "res" / "games.csv")
    parser.add_argument("--as-of", type=date.fromisoformat, default=datetime.now(timezone.utc).date())
    parser.add_argument("--output", type=Path, default=ROOT / "results" / "comparison.json")
    args = parser.parse_args()
    games = [g for g in load_games(args.data) if g.game_date < args.as_of]
    report = build(games)
    report["as_of"] = args.as_of.isoformat()
    report["built_at"] = datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%MZ")
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(report, indent=1) + "\n", encoding="utf-8")
    for name, period in report["periods"].items():
        print(f"\n{name} {period['seasons']} ({period['games']} games)")
        for k, s in period["scores"].items():
            ci = period.get("vs_baseline_log_loss_95", {}).get(k)
            print(f"  {k:12} log loss {s['log_loss']:.4f}  brier {s['brier']:.4f}  acc {s['accuracy']:.3f}" +
                  (f"  vs baseline 95% [{ci[0]:+.4f}, {ci[1]:+.4f}]" if ci else ""))
    print("\ndecision:", report["decision"])
    print("qb:", json.dumps(report["qb_not_usual_2020_on"]))


if __name__ == "__main__":
    main()
