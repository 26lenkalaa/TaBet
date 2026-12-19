"""Download NBA player game logs from NBA.com (via nba_api) into basketball/data/raw/.

One CSV per season and season type, players_<season>_<type>.csv, saved as NBA.com returns it: one row per
player per game, with minutes and the box score. The availability model (models/availability.py) uses them
to see who played, who was missing, and how much each player usually adds.

Like fetch_games.py: finished seasons are downloaded once, the current season every run. NBA.com does not
answer GitHub's servers, so run it on your own machine.

    python3 basketball/src/ingest/fetch_player_logs.py
    python3 basketball/src/ingest/fetch_player_logs.py --first 2024-25 --last 2025-26
"""

from __future__ import annotations

import argparse
import sys
import time
from pathlib import Path

import pandas as pd

BASKETBALL_DIR = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(BASKETBALL_DIR))

from src.ingest.fetch_games import (FIRST_SEASON, PAUSE_SECONDS, PLAYIN_FIRST_SEASON, RAW_DIR,  # noqa: E402
                                    SEASON_TYPES, current_season, fetch_season, seasons_between, start_year)

RAW_PATTERN = "players_*.csv"
REQUIRED_COLUMNS = ["PLAYER_ID", "PLAYER_NAME", "TEAM_ID", "GAME_ID", "GAME_DATE", "MIN", "PTS"]


def raw_path(season: str, season_type: str, raw_dir: Path = RAW_DIR) -> Path:
    return raw_dir / f"players_{season}_{season_type}.csv"


def plan(seasons: list[str], types: list[str], force: bool, now: str, raw_dir: Path = RAW_DIR) -> list[tuple[str, str]]:
    """Which (season, type) pairs to download this run: missing files, and always the current season."""
    jobs = []
    for season in seasons:
        for season_type in types:
            if season_type == "playin" and start_year(season) < start_year(PLAYIN_FIRST_SEASON):
                continue
            if raw_path(season, season_type, raw_dir).exists() and not force and season != now:
                continue
            jobs.append((season, season_type))
    return jobs


def check(frame: pd.DataFrame, season: str, season_type: str) -> None:
    """Catch obviously broken downloads."""
    missing = [column for column in REQUIRED_COLUMNS if column not in frame.columns]
    if missing:
        raise ValueError(f"{season} {season_type} is missing columns: {', '.join(missing)}")
    per_game = frame.groupby("GAME_ID")["TEAM_ID"].nunique()
    if not (per_game == 2).all():
        bad = per_game[per_game != 2].index.tolist()[:5]
        raise ValueError(f"Games without players from both teams in {season} {season_type}: {bad}")


def main(argv: list[str] | None = None) -> int:
    now = current_season()
    parser = argparse.ArgumentParser(description="Download NBA player game logs from NBA.com.")
    parser.add_argument("--first", default=FIRST_SEASON, help=f"first season (default {FIRST_SEASON})")
    parser.add_argument("--last", default=now, help=f"last season (default: current, {now})")
    parser.add_argument("--types", nargs="+", choices=SEASON_TYPES, default=list(SEASON_TYPES),
                        help="parts of the season to download (default: all)")
    parser.add_argument("--force", action="store_true", help="download again even if the file exists")
    args = parser.parse_args(argv)

    try:
        seasons = seasons_between(args.first, args.last)
    except ValueError as error:
        parser.error(str(error))
    jobs = plan(seasons, args.types, args.force, now)
    print(f"Seasons {seasons[0]} to {seasons[-1]}: {len(jobs)} file(s) to download.")
    RAW_DIR.mkdir(parents=True, exist_ok=True)
    for index, (season, season_type) in enumerate(jobs):
        if index:
            time.sleep(PAUSE_SECONDS)
        print(f"{season} {season_type}: downloading...")
        try:
            frame = fetch_season(season, season_type, player_or_team="P")
        except Exception as error:  # nba_api raises plain requests errors
            print(f"Failed on {season} {season_type}: {error}. Files saved so far are kept; rerun to continue.",
                  file=sys.stderr)
            return 1
        if frame.empty:
            print("  no games, skipping")
            continue
        try:
            check(frame, season, season_type)
        except ValueError as error:
            print(f"Bad data: {error}", file=sys.stderr)
            return 1
        frame.to_csv(raw_path(season, season_type), index=False)
        print(f"  saved {len(frame)} player-games ({frame['GAME_ID'].nunique()} games)")
    return 0


if __name__ == "__main__":
    sys.exit(main())
