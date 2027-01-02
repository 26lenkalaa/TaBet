"""Backtest: does accounting for missing players (v4, models/availability.py) beat v3?

Replays every season with both models, each prediction made before its game, and compares them season by
season on the winner (Brier score, log loss), the margin and the total (mean absolute error), and the
over/under against the closing total. Also on the games where it should matter most: those where one team
was missing much more than the other.

Run from the repo root, after db.py and fetch_player_logs.py:

    python3 basketball/src/backtest_availability.py
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

import numpy as np
import pandas as pd

BASKETBALL_DIR = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(BASKETBALL_DIR))

from src import db, over_under  # noqa: E402
from src.ingest.fetch_games import RAW_DIR  # noqa: E402
from src.models import availability  # noqa: E402

BIG_GAP_SHARE = 0.15   # "big absence" games: the 15% with the largest gap in missing value between the teams


def brier(p: pd.Series, y: pd.Series) -> float:
    return float(((p - y) ** 2).mean())


def log_loss(p: pd.Series, y: pd.Series) -> float:
    p = p.clip(1e-6, 1 - 1e-6)
    return float(-(y * np.log(p) + (1 - y) * np.log(1 - p)).mean())


def ou_hit_rate(total: pd.Series, line: pd.Series, actual: pd.Series) -> tuple[float, int]:
    picks = [over_under.pick(t, l) for t, l in zip(total, line)]
    hits = [over_under.hit(c, l, a) for c, l, a in zip(picks, line, actual)]
    graded = [h for h in hits if h is not None]
    return (sum(graded) / len(graded) if graded else float("nan")), len(graded)


def grade(t: pd.DataFrame) -> dict:
    """v3 and v4 side by side on the games in `t`."""
    y = (t["home_pts"] > t["away_pts"]).astype(float)
    margin = t["home_pts"] - t["away_pts"]
    total = t["home_pts"] + t["away_pts"]
    v3_p = pd.Series(np.asarray(availability.norm.cdf(t["v3_margin"] / t["margin_sd"])), index=t.index)
    priced = t.dropna(subset=["total_close"])
    v3_ou, n_ou = ou_hit_rate(priced["v3_home_pts"] + priced["v3_away_pts"], priced["total_close"],
                              priced["home_pts"] + priced["away_pts"])
    v4_ou, _ = ou_hit_rate(priced["predicted_home_pts"] + priced["predicted_away_pts"], priced["total_close"],
                           priced["home_pts"] + priced["away_pts"])
    return {
        "games": len(t),
        "brier_v3": brier(v3_p, y), "brier_v4": brier(t["home_win_prob"], y),
        "logloss_v3": log_loss(v3_p, y), "logloss_v4": log_loss(t["home_win_prob"], y),
        "margin_mae_v3": float((margin - t["v3_margin"]).abs().mean()),
        "margin_mae_v4": float((margin - t["predicted_margin"]).abs().mean()),
        "total_mae_v3": float((total - t["v3_home_pts"] - t["v3_away_pts"]).abs().mean()),
        "total_mae_v4": float((total - t["predicted_home_pts"] - t["predicted_away_pts"]).abs().mean()),
        "ou_games": n_ou, "ou_v3": v3_ou, "ou_v4": v4_ou,
    }


def compare(rated: pd.DataFrame, odds: pd.DataFrame) -> pd.DataFrame:
    """One row per season (after the first, which has nothing to learn from), one for all of them, and one
    for the big-absence games of all of them."""
    t = rated.merge(odds[["game_id", "total_close"]].drop_duplicates("game_id"), on="game_id", how="left")
    t = t[t["season"] != t["season"].min()]
    gap = ((t["home_off_missing"] + t["home_def_missing"]) - (t["away_off_missing"] + t["away_def_missing"])).abs()
    rows = [{"part": season, **grade(t[t["season"] == season])} for season in sorted(t["season"].unique())]
    rows.append({"part": "all", **grade(t)})
    rows.append({"part": f"big absences (top {BIG_GAP_SHARE:.0%})", **grade(t[gap >= gap.quantile(1 - BIG_GAP_SHARE)])})
    return pd.DataFrame(rows)


def describe(table: pd.DataFrame) -> str:
    lines = [f"{'':<24}{'games':>6}  {'Brier v3':>8} {'v4':>6}  {'margin MAE v3':>13} {'v4':>5}  "
             f"{'total MAE v3':>12} {'v4':>5}  {'O/U v3':>6} {'v4':>6}"]
    for r in table.itertuples(index=False):
        lines.append(f"{r.part:<24}{r.games:>6}  {r.brier_v3:>8.4f} {r.brier_v4:>6.4f}  {r.margin_mae_v3:>13.2f} "
                     f"{r.margin_mae_v4:>5.2f}  {r.total_mae_v3:>12.2f} {r.total_mae_v4:>5.2f}  "
                     f"{r.ou_v3:>6.1%} {r.ou_v4:>6.1%}")
    return "\n".join(lines)


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Backtest the availability model (v4) against v3.")
    parser.add_argument("--db", type=Path, default=db.DB_FILE, help="database file built by db.py")
    parser.add_argument("--raw-dir", type=Path, default=RAW_DIR, help="folder with fetch_player_logs.py's files")
    args = parser.parse_args(argv)
    try:
        engine = db.connect(args.db, must_exist=True)
        games = db.read_games(engine, possessions=True)
        players = availability.load_players(args.raw_dir)
    except (FileNotFoundError, ValueError) as error:
        print(f"Error: {error}", file=sys.stderr)
        return 1

    rated, model = availability.rate_games(games, players)
    print(describe(compare(rated, db.read_odds(engine))))
    print(f"\nLearned from every season: each point of missing offense (Game Score) is worth "
          f"{model.effects['off_missing']:+.2f} points to the team; each point of the opponent's missing "
          f"defense {model.effects['opp_def_missing']:+.2f}.")
    print(f"Bench rates (Game Score per minute): offense {model.bench[0]:.3f}, defense {model.bench[1]:.3f}.")
    return 0


if __name__ == "__main__":
    sys.exit(main())
