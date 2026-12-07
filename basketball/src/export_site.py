"""Export NBA forecasts for TaBet's static site.

Writes one JSON snapshot, site/data/basketball.json,
which the NBA page (basketball.html) reads. It holds:

  * reports: for each exported season, every game with the model's pregame
    forecast, the final score and the market's closing line, plus a summary;
  * upcoming: forecasts for the scheduled games of the next few days;
  * teams: each team's current offense, defense and pace ratings with league ranks, and league: the
    averages and effects they are measured against (the game detail panel explains forecasts with them);
  * box scores (shooting, rebounds, assists, turnovers) for played games, from games.csv;
  * the availability model (v4) when its files are there (build_availability.py): who was missing in each
    played game, and for games still to come, the rotation players the NBA's injury report lists as out
    or doubtful, with what that does to the forecast. Without the files the forecasts are v3's;
  * an over/under pick for every game with a market total (over_under.py). Only the pick is written,
    never the line: The Odds API's lines must not be published.

Run from the repo root, after db.py (and fetch_schedule.py for upcoming games):

    python3 basketball/src/export_site.py
    python3 basketball/src/export_site.py --seasons 2024-25 2025-26 --days 7
    python3 basketball/src/export_site.py --sync-picks   # share the pick ledger with the daily job

Upcoming picks need the live odds: run basketball/src/ingest/fetch_live_odds.py --from-bucket first.

Commit the regenerated JSON to update the site on its next deployment.
"""

from __future__ import annotations

import argparse
import json
import sys
import urllib.request
from datetime import date, datetime, timedelta, timezone
from pathlib import Path

import pandas as pd
from scipy.stats import norm

BASKETBALL_DIR = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(BASKETBALL_DIR))

from src import backtest, build_availability, db, over_under, predict, storage  # noqa: E402
from src.ingest import fetch_live_odds  # noqa: E402
from src.ingest.fetch_schedule import SCHEDULE_FILE  # noqa: E402
from src.models import availability, situational  # noqa: E402

SITE_DATA = BASKETBALL_DIR.parent / "site" / "data" / "basketball.json"
MODEL = "situational"         # v3, which v4 builds on
V4_NAME = backtest.AVAILABILITY_VERSION
INJURY_REPORT_URL = "https://ta-bet-ml-model-edition.vercel.app/api/live/nba"   # the site's own API (backend/)
SEASONS_EXPORTED = 2    # the newest seasons in the database
UPCOMING_DAYS = 14
PRIVATE = "private"   # key of the per-game values that must not reach the public JSON
# Box-score columns per team, in this order, as [home, away] lists on each played game.
BOX_COLUMNS = ["fgm", "fga", "fg3m", "fg3a", "ftm", "fta", "reb", "ast", "tov"]


def number(value, digits: int):
    """A rounded number, or None where the value is missing."""
    if pd.isna(value):
        return None
    return round(float(value), digits) if digits else int(round(float(value)))


def over_under_calls(games: pd.DataFrame, ledger: pd.DataFrame, sd: float = over_under.TOTAL_SD) -> pd.DataFrame:
    """Each game's pick and whether it hit, as columns ou and ou_hit.

    Against the closing total where the historical odds have one; otherwise the pick the site showed
    before the game, graded against the line it was made from (the ledger).
    """
    saved = ledger.drop_duplicates("game_id").set_index("game_id")
    picks, hits = [], []
    for game in games.itertuples(index=False):
        if not over_under.missing(game.total_close):
            line = game.total_close
            choice = over_under.pick(game.predicted_home_pts + game.predicted_away_pts, line, sd)
        elif game.game_id in saved.index:
            line, choice = saved.at[game.game_id, "total"], saved.at[game.game_id, "pick"]
        else:
            line, choice = None, None
        picks.append(choice)
        hits.append(over_under.hit(choice, line, game.home_pts + game.away_pts))
    # object columns keep None as None (a string column would turn it into NaN, which JSON cannot hold)
    return games.assign(ou=pd.Series(picks, index=games.index, dtype=object),
                        ou_hit=pd.Series(hits, index=games.index, dtype=object))


def box_scores(box: pd.DataFrame | None) -> dict[str, list[list[int]]]:
    """{game_id: [home BOX_COLUMNS, away BOX_COLUMNS]} from games.csv; games missing a number are left out."""
    if box is None:
        return {}
    columns = [f"{side}_{name}" for side in ("home", "away") for name in BOX_COLUMNS]
    if any(column not in box.columns for column in columns):
        return {}
    complete = box.dropna(subset=columns)
    half = len(BOX_COLUMNS)
    return {row[0]: [list(map(int, row[1:half + 1])), list(map(int, row[half + 1:]))]
            for row in complete[["game_id", *columns]].itertuples(index=False)}


def team_ratings(fitted, games: pd.DataFrame) -> tuple[dict, dict]:
    """(teams, league): the ratings after the last game, for the teams of the newest season.

    off: points per 100 possessions above an average offense; def: points per 100 fewer than an average
    defense allows (both higher is better); pace: possessions per game above average. Ranks are 1-30, 1 best
    (for pace: fastest).
    """
    base = fitted.base
    newest = games[games["season"] == games["season"].max()].sort_values("date")
    codes = {}
    for side in ("home", "away"):
        codes.update(zip(newest[f"{side}_team_id"].astype(int), newest[side]))
    rows = pd.DataFrame([{"code": code, "off": base.offense.get(team, 0.0), "def": -base.defense.get(team, 0.0),
                          "pace": base.pace.get(team, 0.0)} for team, code in codes.items()])
    rows["net"] = rows["off"] + rows["def"]
    for column in ("off", "def", "pace", "net"):
        rows[f"{column}_rank"] = rows[column].rank(ascending=False, method="min").astype(int)
    teams = {row["code"]: {key: (number(value, 1) if isinstance(value, float) else int(value))
                           for key, value in row.items() if key != "code"}
             for row in rows.sort_values("code").to_dict("records")}
    league = {"efficiency": number(base.league_efficiency, 1), "pace": number(base.league_pace, 1),
              "home_edge": number(base.home_edge, 2),
              "effects": {name: number(value, 2) for name, value in fitted.effects.items()}}
    return teams, league


def season_report(table: pd.DataFrame, season: str, ledger: pd.DataFrame | None = None,
                  box: dict | None = None, sd: float = over_under.TOTAL_SD) -> dict:
    """One season's games and scores. `table` is backtest.build_table()'s result."""
    games = table[table["season"] == season].sort_values(["date", "game_id"])
    games = over_under_calls(games, over_under.empty_ledger() if ledger is None else ledger, sd)
    graded = [result for result in games["ou_hit"] if result is not None]
    priced = games.dropna(subset=["market_home_win_prob"])
    summary = {
        "season": season,
        "games": len(games),
        "scored_games": len(priced),            # games with a market price, scored for model and market alike
        "missing_odds": len(games) - len(priced),
        "model_brier": number(backtest.brier_score(priced["home_win_prob"], priced["home_won"]), 4)
        if len(priced) else None,
        "market_brier": number(backtest.brier_score(priced["market_home_win_prob"], priced["home_won"]), 4)
        if len(priced) else None,
        "model_brier_all": number(backtest.brier_score(games["home_win_prob"], games["home_won"]), 4),
        "ou_picks": len(graded),                          # over/under picks graded (pushes left out)
        "ou_hits": int(sum(graded)),
    }
    rows = [{
        "game_id": game.game_id, "game_date": game.date, "game_type": game.game_type,
        "home_team": game.home, "away_team": game.away,
        "home_score": int(game.home_pts), "away_score": int(game.away_pts),
        "p_home": number(game.home_win_prob, 4), "margin": number(game.predicted_margin, 1),
        "market_p_home": number(game.market_home_win_prob, 4), "spread": number(game.spread_close, 1),
        "ou": game.ou, "ou_hit": game.ou_hit, "box": (box or {}).get(game.game_id),
        "missing": missing_names(game),
    } for game in games.itertuples(index=False)]
    return {"summary": summary, "games": rows}


def missing_names(game) -> list[list[str]] | None:
    """[home names, away names] of the rotation players who sat out a played game; None if nobody or unknown."""
    home, away = getattr(game, "home_missing", None), getattr(game, "away_missing", None)
    if not isinstance(home, list) or not isinstance(away, list) or not (home or away):
        return None
    return [home, away]


def injury_changes(game, injuries: dict | None) -> tuple[float, float, list, list]:
    """(home points change, away points change, home players counted, away players counted) for a game
    still to come, from the injury report and the teams' rotations. Zero without either."""
    if not injuries or not injuries.get("report"):
        return 0.0, 0.0, [], []
    listed = next((g for g in injuries["report"].get("games", [])
                   if g.get("date") == game.date and g.get("home") == game.home and g.get("away") == game.away), None)
    if listed is None:
        return 0.0, 0.0, [], []
    sides = {}
    for side in ("home", "away"):
        code = getattr(game, side)
        report = listed.get("teams", {}).get(code, {}).get("players", [])
        sides[side] = availability.upcoming_missing(injuries["forms"].get("teams", {}).get(code, []), report)
    effects = injuries["effects"]
    home = effects["off_missing"] * sides["home"][0] + effects["opp_def_missing"] * sides["away"][1]
    away = effects["off_missing"] * sides["away"][0] + effects["opp_def_missing"] * sides["home"][1]
    return home, away, sides["home"][2], sides["away"][2]


def upcoming_games(games: pd.DataFrame, schedule: pd.DataFrame, as_of: date, days: int,
                   lines: dict | None = None, sd: float = over_under.TOTAL_SD,
                   injuries: dict | None = None) -> list[dict]:
    """Forecasts for scheduled games from `as_of` through the next `days` days.

    `injuries` ({effects, forms, report}) adds v4's missing-player change for games in the injury report.

    `lines` is over_under.lines_by_game()'s result: a game with a market total gets an over/under pick.

    Ratings are the ones after the last game played. Rest and travel follow the schedule, so a team's
    second upcoming game counts its first upcoming game as its previous one.
    """
    played_ids = set(games["game_id"])
    last = (as_of + timedelta(days=days)).isoformat()
    todo = schedule[(~schedule["game_id"].isin(played_ids)) & (schedule["date"] >= as_of.isoformat())
                    & (schedule["date"] <= last)]
    if todo.empty:
        return []

    fitted = predict.fit(games, MODEL)
    # tip-off times (UTC) from fetch_schedule.py; schedules saved before it kept them have none
    tipoff = dict(zip(todo["game_id"], todo["tipoff"].fillna(""))) if "tipoff" in todo.columns else {}
    columns = ["game_id", "date", "home_team_id", "home", "away_team_id", "away"]
    timeline = situational.add_situation(pd.concat([games[columns], todo[columns]], ignore_index=True))
    timeline = timeline[timeline["game_id"].isin(set(todo["game_id"]))]

    result = []
    for game in timeline.itertuples(index=False):
        home_id, away_id = int(game.home_team_id), int(game.away_team_id)
        adjustment = fitted.adjustment(game.back_to_back, game.long_rest, game.travel_1000km)
        rated_margin = fitted.base.predict(home_id, away_id)[1]
        margin = rated_margin + adjustment
        home_court = rated_margin - fitted.base.predict(home_id, away_id, neutral=True)[1]
        home_pts, away_pts = fitted.base.predict_score(home_id, away_id)
        home_change, away_change, home_out, away_out = injury_changes(game, injuries)
        injury = home_change - away_change
        margin += injury
        home_pts, away_pts = home_pts + home_change, away_pts + away_change
        line = (lines or {}).get((game.date, game.home, game.away), (None, None))[0]
        result.append({
            "game_id": game.game_id, "game_date": game.date, "home_team": game.home, "away_team": game.away,
            **({"tipoff": tipoff[game.game_id]} if tipoff.get(game.game_id) else {}),
            "p_home": number(norm.cdf(margin / fitted.base.margin_sd), 4), "margin": number(margin, 1),
            "home_pts": number(home_pts + adjustment / 2, 0), "away_pts": number(away_pts - adjustment / 2, 0),
            "home_rest_days": number(game.home_rest_days, 0), "away_rest_days": number(game.away_rest_days, 0),
            "ou": over_under.pick(home_pts + away_pts, line, sd),   # rest and travel shift the margin, not the total
            # the margin, in parts that add up to it: team ratings on a neutral court, home court, rest and
            # travel, and (v4) players the injury report lists
            "why": {"ratings": number(rated_margin - home_court, 1), "home_court": number(home_court, 1),
                    "rest_travel": number(adjustment, 1),
                    **({"injuries": number(injury, 1)} if injuries else {})},
            **({"out": {"home": home_out, "away": away_out}} if injuries else {}),
            # for the private pick ledger only: public_payload() removes it before the JSON is written
            PRIVATE: {"model_total": number(home_pts + away_pts, 1),
                      "p_over": number(over_under.p_over(home_pts + away_pts, line, sd), 4)},
        })
    return result


def build_payload(games: pd.DataFrame, odds: pd.DataFrame, schedule: pd.DataFrame | None, as_of: date,
                  seasons: list[str] | None = None, days: int = UPCOMING_DAYS,
                  live_odds: pd.DataFrame | None = None, ledger: pd.DataFrame | None = None,
                  box: pd.DataFrame | None = None, missing: pd.DataFrame | None = None,
                  forms: dict | None = None, injury_report: dict | None = None) -> dict:
    """Everything the NBA page shows. Only games before `as_of` count as played.

    `live_odds` (fetch_live_odds.py's latest file) gives the upcoming games their over/under picks;
    `ledger` (over_under.py) grades the picks of played games the historical odds do not cover.
    `box` (games.csv from clean.py) adds each played game's box score.
    `missing` and `forms` (build_availability.py) switch the forecasts to v4; `injury_report` (the site's
    /api/live/nba) says who is likely out of the games still to come.
    """
    games = games[games["date"] < as_of.isoformat()]
    if games.empty:
        raise ValueError(f"No games before {as_of.isoformat()} in the database.")
    table = backtest.build_table(games, odds, MODEL)
    fitted = table.attrs["fitted"]
    effects = None
    if missing is not None:
        table, effects = availability.apply(table, missing)

    known = sorted(table["season"].unique())
    seasons = seasons or known[-SEASONS_EXPORTED:]
    unknown = [season for season in seasons if season not in known]
    if unknown:
        raise ValueError(f"No games for season {', '.join(unknown)}. Seasons available: {', '.join(known)}")

    boxes = box_scores(box)
    sd = over_under.total_sd(table)
    teams, league = team_ratings(fitted, games)
    injuries = None if effects is None else {"effects": effects, "forms": forms or {}, "report": injury_report}
    if effects is not None:
        league["injury_effects"] = {name: number(value, 2) for name, value in effects.items()}
    return {
        "as_of": as_of.isoformat(),
        "model": V4_NAME if effects is not None else backtest.MODELS[MODEL][0],
        "results_through": str(games["date"].max()),
        "reports": [season_report(table, season, ledger, boxes, sd) for season in sorted(set(seasons), reverse=True)],
        "upcoming": [] if schedule is None else upcoming_games(games, schedule, as_of, days,
                                                               over_under.lines_by_game(live_odds), sd, injuries),
        "injury_report": (injury_report or {}).get("published_et") if effects is not None else None,
        "has_schedule": schedule is not None,
        "teams": teams,
        "league": league,
        "box_columns": BOX_COLUMNS,
    }


def read_injury_report(source: str) -> dict | None:
    """The injury report from the site's API (a URL) or a saved file; None, with a warning, if unavailable."""
    if not source:
        return None
    try:
        if source.startswith("http"):
            request = urllib.request.Request(source, headers={"User-Agent": "TaBet export_site"})
            with urllib.request.urlopen(request, timeout=30) as response:
                return json.loads(response.read().decode("utf-8"))
        return json.loads(Path(source).read_text(encoding="utf-8"))
    except (OSError, ValueError) as error:
        print(f"Warning: no injury report ({error}); upcoming forecasts ignore injuries.", file=sys.stderr)
        return None


def public_payload(payload: dict) -> dict:
    """`payload` without the private values (P(over), which with the predicted score would give the line away)."""
    return {**payload, "upcoming": [{key: value for key, value in game.items() if key != PRIVATE}
                                    for game in payload["upcoming"]]}


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Export NBA forecasts for TaBet's static site.")
    parser.add_argument("--seasons", nargs="+", help=f"seasons to export, e.g. 2025-26 "
                        f"(default: the newest {SEASONS_EXPORTED} in the database)")
    parser.add_argument("--days", type=int, default=UPCOMING_DAYS,
                        help=f"days of upcoming games to forecast (default {UPCOMING_DAYS})")
    parser.add_argument("--as-of", type=date.fromisoformat, default=datetime.now(timezone.utc).date(),
                        help="snapshot date, YYYY-MM-DD (default: today, UTC); games on or after it are not used")
    parser.add_argument("--db", type=Path, default=db.DB_FILE, help="database file built by db.py")
    parser.add_argument("--schedule", type=Path, default=SCHEDULE_FILE, help="schedule from fetch_schedule.py")
    parser.add_argument("--output", type=Path, default=SITE_DATA, help="where to write the JSON")
    parser.add_argument("--missing", type=Path, default=build_availability.MISSING_FILE,
                        help="build_availability.py's missing-player table (without it: v3 forecasts)")
    parser.add_argument("--forms", type=Path, default=build_availability.FORMS_FILE,
                        help="build_availability.py's team rotations")
    parser.add_argument("--injuries", default=INJURY_REPORT_URL,
                        help="the injury report: the site's /api/live/nba URL or a saved JSON file; '' for none")
    parser.add_argument("--box-scores", type=Path, default=db.GAMES_FILE,
                        help="games.csv from clean.py, for the box scores of played games")
    parser.add_argument("--live-odds", type=Path, default=fetch_live_odds.LIVE_ODDS_FILE,
                        help="latest odds from fetch_live_odds.py, for the upcoming over/under picks")
    parser.add_argument("--ledger", type=Path, default=over_under.LEDGER_FILE,
                        help="saved over/under picks and their lines (kept private, never published)")
    parser.add_argument("--sync-picks", action="store_true",
                        help="read the pick ledger from the private Supabase bucket and save it back "
                             "(what the daily job does; needs SUPABASE_URL and SUPABASE_SECRET_KEY)")
    args = parser.parse_args(argv)

    try:
        if args.sync_picks:
            fetch_live_odds.load_dotenv(BASKETBALL_DIR / ".env")
            if not storage.configured():
                raise ValueError("SUPABASE_URL and SUPABASE_SECRET_KEY must be set to use --sync-picks.")
            ledger = over_under.download_ledger()
        else:
            ledger = over_under.read_ledger(args.ledger)
        engine = db.connect(args.db, must_exist=True)
        schedule = pd.read_csv(args.schedule, dtype={"game_id": str}) if args.schedule.exists() else None
        live_odds = fetch_live_odds.read_latest(args.live_odds) if args.live_odds.exists() else None
        box = pd.read_csv(args.box_scores, dtype={"game_id": str}) if args.box_scores.exists() else None
        missing = build_availability.read_missing(args.missing)
        forms = build_availability.read_forms(args.forms)
        report = read_injury_report(args.injuries) if missing is not None else None
        payload = build_payload(db.read_games(engine, possessions=True), db.read_odds(engine), schedule,
                                args.as_of, args.seasons, args.days, live_odds, ledger, box, missing, forms, report)
        ledger = over_under.update_ledger(ledger, payload["upcoming"], over_under.lines_by_game(live_odds))
        args.ledger.parent.mkdir(parents=True, exist_ok=True)
        ledger.to_csv(args.ledger, index=False)
        if args.sync_picks:
            over_under.upload_ledger(ledger)
    except (OSError, ValueError) as error:   # FileNotFoundError is an OSError
        print(f"Error: {error}", file=sys.stderr)
        return 1

    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(public_payload(payload), separators=(",", ":"), allow_nan=False) + "\n", encoding="utf-8")
    seasons = ", ".join(f"{report['summary']['season']} ({report['summary']['games']} games)"
                        for report in payload["reports"])
    print(f"Wrote {args.output}")
    print(f"  model: {payload['model']}" + (f", injury report {payload['injury_report']} ET" if payload.get("injury_report") else ""))
    print(f"  seasons: {seasons}")
    print(f"  upcoming games: {len(payload['upcoming'])} "
          f"({sum(game['ou'] is not None for game in payload['upcoming'])} with an over/under pick)")
    if live_odds is None:
        print(f"  {args.live_odds} not found, so upcoming games have no over/under pick. "
              "Run basketball/src/ingest/fetch_live_odds.py --from-bucket first.")
    if schedule is None:
        print(f"  {args.schedule} not found, so there are no upcoming games. "
              "Run basketball/src/ingest/fetch_schedule.py first to include them.")
    return 0


if __name__ == "__main__":
    sys.exit(main())
