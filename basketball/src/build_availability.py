"""Build the two small files the availability model (v4) needs, from the player game logs.

The player logs are large and come from NBA.com, which only answers home connections, so this runs on the
Mac (refresh_site.sh) and its output is committed for everyone else, including the GitHub job:

  * basketball/data/processed/missing_players.csv: for every game, each team's missing offense and defense
    (Game Score per game above a bench player) and who was missing;
  * basketball/data/processed/player_forms.json: each team's current rotation and what each player adds,
    for the games still to come (matched against the NBA's injury report by export_site.py).

Run from the repo root, after db.py and fetch_player_logs.py:

    python3 basketball/src/build_availability.py
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import pandas as pd

BASKETBALL_DIR = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(BASKETBALL_DIR))

from src import db  # noqa: E402
from src.ingest.fetch_games import RAW_DIR  # noqa: E402
from src.models import availability  # noqa: E402

PROCESSED = BASKETBALL_DIR / "data" / "processed"
MISSING_FILE = PROCESSED / "missing_players.csv"
FORMS_FILE = PROCESSED / "player_forms.json"
NUMBERS = [f"{side}_{kind}_missing" for side in availability.SIDES for kind in ("off", "def")]


def team_codes(games: pd.DataFrame) -> dict[int, str]:
    """Team id -> code, as of each team's latest game."""
    codes: dict[int, str] = {}
    for side in availability.SIDES:
        latest = games.sort_values("date").drop_duplicates(f"{side}_team_id", keep="last")
        codes.update(zip(latest[f"{side}_team_id"].astype(int), latest[side]))
    return codes


def build(games: pd.DataFrame, players: pd.DataFrame) -> tuple[pd.DataFrame, dict]:
    """(missing table as saved, forms as saved)."""
    bench = availability.bench_rates(availability.game_score_parts(players))
    missing, forms, recent = availability.missing_value(games, players, bench)
    table = missing[["game_id"] + NUMBERS].round(2)
    for side in availability.SIDES:
        table[f"{side}_missing"] = missing[f"{side}_missing"].map("; ".join)
    saved_forms = {
        "results_through": str(games["date"].max()),
        "bench": [round(bench[0], 4), round(bench[1], 4)],
        "teams": availability.team_forms(forms, recent, bench, team_codes(games)),
    }
    return table, saved_forms


def read_missing(file: Path = MISSING_FILE) -> pd.DataFrame | None:
    """The saved missing table, with the names back as lists; None if it has not been built."""
    if not file.exists():
        return None
    table = pd.read_csv(file, dtype={"game_id": str}, keep_default_na=False, na_values={c: [""] for c in NUMBERS})
    for side in availability.SIDES:
        table[f"{side}_missing"] = table[f"{side}_missing"].map(lambda s: [n for n in str(s).split("; ") if n])
    return table


def read_forms(file: Path = FORMS_FILE) -> dict | None:
    return json.loads(file.read_text(encoding="utf-8")) if file.exists() else None


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Build the availability model's files from the player logs.")
    parser.add_argument("--db", type=Path, default=db.DB_FILE, help="database file built by db.py")
    parser.add_argument("--raw-dir", type=Path, default=RAW_DIR, help="folder with fetch_player_logs.py's files")
    parser.add_argument("--missing", type=Path, default=MISSING_FILE, help="where to write the missing table")
    parser.add_argument("--forms", type=Path, default=FORMS_FILE, help="where to write the rotations")
    args = parser.parse_args(argv)
    try:
        games = db.read_games(db.connect(args.db, must_exist=True))
        players = availability.load_players(args.raw_dir)
    except (FileNotFoundError, ValueError) as error:
        print(f"Error: {error}", file=sys.stderr)
        return 1
    table, forms = build(games, players)
    args.missing.parent.mkdir(parents=True, exist_ok=True)
    table.to_csv(args.missing, index=False)
    args.forms.write_text(json.dumps(forms, indent=1) + "\n", encoding="utf-8")
    with_missing = int((table["home_missing"] != "").sum() + (table["away_missing"] != "").sum())
    print(f"Wrote {args.missing} ({len(table)} games, {with_missing} team-games with someone missing)")
    print(f"Wrote {args.forms} ({len(forms['teams'])} teams' rotations, results through {forms['results_through']})")
    return 0


if __name__ == "__main__":
    sys.exit(main())
