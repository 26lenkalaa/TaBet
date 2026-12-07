"""Export NFL game forecasts for TaBet's static site."""

import argparse
import json
import hashlib
from datetime import date, datetime, timezone
from pathlib import Path

from backtest import evaluate, log_loss
from compare import build as compare_models
from data import load_fixtures, load_games
from model import SITE_VARIANT, VARIANTS, forecast, rated
from prospective import LOG, MODEL_VERSION, kickoff_utc, read_log
from qb import not_usual_games, expected, last_starters

ROOT = Path(__file__).resolve().parent.parent
SITE_DATA = ROOT / "site" / "data" / "football.json"


def prospective_record(entries: list[dict[str, object]], games: list) -> dict[str, object]:
    """Logged pregame forecasts with the result attached (the log itself is never changed)."""
    finals = {g.game_id: g for g in games}
    rows, losses, briers, right = [], [], [], 0
    for e in entries:
        g = finals.get(str(e["game_id"]))
        row = {k: e[k] for k in ("game_id", "season", "week", "home_team", "away_team", "kickoff_utc", "created_at",
                                 "history_through", "model_version", "p_home", "explain", "qb") if k in e}
        if g is not None:
            row["result"] = {"home_score": g.home_score, "away_score": g.away_score}
            if g.home_score != g.away_score:
                won = g.home_score > g.away_score
                losses.append(log_loss(float(e["p_home"]), won))
                briers.append((float(e["p_home"]) - won) ** 2)
                right += (float(e["p_home"]) >= 0.5) == won
        rows.append(row)
    n = len(losses)
    return {"since": min((str(e["created_at"]) for e in entries), default=None), "logged": len(rows), "scored": n,
            "accuracy": right / n if n else None, "brier": sum(briers) / n if n else None,
            "log_loss": sum(losses) / n if n else None, "games": rows}


def build_payload(source: Path, seasons: list[int], as_of: date, log_path: Path = LOG) -> dict[str, object]:
    if not seasons:
        raise ValueError("Choose at least one season.")
    settings = VARIANTS[SITE_VARIANT]
    games = [game for game in load_games(source) if game.game_date < as_of]
    qb_not_usual = not_usual_games(games)
    reports: list[dict[str, object]] = []
    for season in sorted(set(seasons), reverse=True):
        if not any(game.season == season for game in games):
            continue  # A new season may have fixtures but no results yet.
        rows, summary = evaluate(games, season, settings)
        base = {r["game_id"]: r["p_home"] for r in evaluate(games, season)[0]}
        for row in rows:
            row["baseline_p_home"] = base[row["game_id"]]
            row["qb_not_usual"] = row["game_id"] in qb_not_usual
        reports.append({"summary": summary, "games": rows})

    starters = last_starters(games)
    upcoming: list[dict[str, object]] = []
    for fixture in load_fixtures(source):
        if fixture.game_date < as_of or fixture.season != max(seasons):
            continue
        prediction = forecast(games, fixture.home_team, fixture.away_team, fixture.game_date, fixture.season,
                              fixture.neutral, fixture.home_rest, fixture.away_rest, settings)
        baseline = forecast(games, fixture.home_team, fixture.away_team, fixture.game_date, fixture.season, fixture.neutral)
        kickoff = kickoff_utc(fixture)
        upcoming.append({"game_id": fixture.game_id, **prediction,
                         "baseline_p_home": baseline["outcome_probabilities"]["home"],
                         "kickoff_utc": kickoff.strftime("%Y-%m-%dT%H:%MZ") if kickoff else None,
                         "qb": expected(fixture, starters)})
    upcoming.sort(key=lambda game: (str(game["game_date"]), str(game["kickoff_utc"] or "")))

    # Each team's rating at the cutoff, for the site's "How it works" page.
    model = rated(games, as_of, max(max(seasons), max(g.season for g in games)), settings) if games else None
    ratings = [{"team": team, "rating": round(rating, 1)} for team, rating in (model.ratings.items() if model else [])]
    ratings.sort(key=lambda row: (-row["rating"], row["team"]))
    comparison = compare_models(games)
    return {
        "as_of": as_of.isoformat(),
        "results_through": max(game.game_date for game in games).isoformat() if games else None,
        "source": "https://github.com/nflverse/nfldata/blob/master/data/games.csv",
        "source_sha256": hashlib.sha256(source.read_bytes()).hexdigest(),
        "model": f"elo_{settings.name}",
        "model_version": MODEL_VERSION,
        "model_settings": settings.describe(),
        "reports": reports,
        "upcoming": upcoming,
        "ratings": ratings,
        "comparison": comparison,
        "prospective": prospective_record(read_log(log_path), games),
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("seasons", nargs="+", type=int)
    parser.add_argument("--data", type=Path, default=ROOT / "Football" / "res" / "games.csv")
    parser.add_argument("--as-of", type=date.fromisoformat, default=datetime.now(timezone.utc).date())
    parser.add_argument("--output", type=Path, default=SITE_DATA)
    args = parser.parse_args()
    try:
        payload = build_payload(args.data, args.seasons, args.as_of)
        args.output.parent.mkdir(parents=True, exist_ok=True)
        args.output.write_text(json.dumps(payload, separators=(",", ":")) + "\n", encoding="utf-8")
    except (OSError, ValueError, KeyError) as error:
        parser.error(str(error))
    print(f"Wrote {args.output}")


if __name__ == "__main__":
    main()
