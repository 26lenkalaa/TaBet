"""Over/under picks: does the model expect more or fewer points than the sportsbooks' total?

The model predicts each team's score, so its total is home + away points. Where the market's total
(the over/under line) is lower, the pick is "over"; where it is higher, "under".

The site shows only the pick and, once the game is played, whether it hit. Never the line itself:
The Odds API's terms do not allow publishing its data. The lines stay in a private ledger,
ou_picks.csv, kept in the same Supabase bucket as the live odds (and in basketball/data/raw/ locally),
so a pick made before tip-off can still be graded after the game.

Past seasons are graded against the closing totals in the historical odds data instead.
"""

from __future__ import annotations

import io
import math
from pathlib import Path

import pandas as pd

from src import storage
from src.ingest import fetch_live_odds

BASKETBALL_DIR = Path(__file__).resolve().parents[1]
LEDGER_FILE = BASKETBALL_DIR / "data" / "raw" / "ou_picks.csv"
LEDGER_OBJECT = "ou_picks.csv"
LEDGER_COLUMNS = ["game_id", "date", "home", "away", "total", "pick", "line_utc"]


def missing(value) -> bool:
    return value is None or (isinstance(value, float) and math.isnan(value))


def pick(model_total, line) -> str | None:
    """'over' if the model expects more points than the line, 'under' if fewer, None if level or unknown."""
    if missing(model_total) or missing(line) or model_total == line:
        return None
    return "over" if model_total > line else "under"


def hit(choice: str | None, line, actual_total) -> bool | None:
    """Whether the pick won. None without a pick, or on a push (the total lands exactly on the line)."""
    if choice is None or missing(line) or missing(actual_total) or actual_total == line:
        return None
    return bool((actual_total > line) == (choice == "over"))   # a plain bool, so json can write it


def lines_by_game(live_odds: pd.DataFrame | None) -> dict[tuple[str, str, str], tuple[float, str]]:
    """{(date, home, away): (total, retrieved_utc)} for every game in the live odds that has a total."""
    if live_odds is None or live_odds.empty:
        return {}
    priced = live_odds.dropna(subset=["total"])
    return {(str(row.date), row.home, row.away): (float(row.total), str(row.retrieved_utc))
            for row in priced.itertuples(index=False)}


def update_ledger(ledger: pd.DataFrame, upcoming: list[dict],
                  lines: dict[tuple[str, str, str], tuple[float, str]]) -> pd.DataFrame:
    """Add or refresh the picks for upcoming games that have a line.

    A game already in the ledger keeps its row unless this line is newer, so the row left after
    tip-off holds the last line seen before the game: the one its pick is graded against.
    """
    fresh = []
    for game in upcoming:
        key = (game["game_date"], game["home_team"], game["away_team"])
        if game.get("ou") and key in lines:
            total, retrieved = lines[key]
            fresh.append({"game_id": game["game_id"], "date": key[0], "home": key[1], "away": key[2],
                          "total": total, "pick": game["ou"], "line_utc": retrieved})
    combined = pd.concat([ledger[LEDGER_COLUMNS], pd.DataFrame(fresh, columns=LEDGER_COLUMNS)],
                         ignore_index=True)
    combined = combined.sort_values(["game_id", "line_utc"]).drop_duplicates("game_id", keep="last")
    return combined.sort_values(["date", "game_id"]).reset_index(drop=True)


def empty_ledger() -> pd.DataFrame:
    return pd.DataFrame(columns=LEDGER_COLUMNS)


def parse_ledger(text: str) -> pd.DataFrame:
    ledger = pd.read_csv(io.StringIO(text), dtype={"game_id": str, "date": str, "line_utc": str})
    return ledger[LEDGER_COLUMNS] if len(ledger.columns) else empty_ledger()


def read_ledger(file: Path = LEDGER_FILE) -> pd.DataFrame:
    return parse_ledger(file.read_text(encoding="utf-8")) if file.exists() else empty_ledger()


def download_ledger() -> pd.DataFrame:
    """The ledger in the bucket; empty before the first pick is saved."""
    try:
        return parse_ledger(storage.get(fetch_live_odds.BUCKET, LEDGER_OBJECT).decode("utf-8"))
    except OSError as error:
        if "HTTP 400" in str(error) or "HTTP 404" in str(error):   # Supabase answers 400 or 404 for a missing file
            return empty_ledger()
        raise


def upload_ledger(ledger: pd.DataFrame) -> str:
    return storage.put(fetch_live_odds.BUCKET, LEDGER_OBJECT, ledger.to_csv(index=False).encode("utf-8"))
