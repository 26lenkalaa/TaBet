"""Over/under picks: does the model expect more or fewer points than the sportsbooks' total?

The model predicts each team's score, so its total is home + away points. The real total is treated
as normally distributed around that prediction, with the spread of the model's past misses (about 18.7
points): P(over) = 1 - Phi((line - predicted total) / sd). The pick is the side above 50%, which is the
same as "over" where the line is below the predicted total.

P(over) is kept in the private ledger only, never on the site. Checked against 8,831 closing totals
(2008-2026), these probabilities were no better than saying 50% every time: the line already holds what
the ratings know. The ledger lets us see whether that changes as the model improves; until it does, a
percentage on the page would overstate the picks. (A uniform distribution fits the misses worse: 8% of
games fall outside a uniform range with the same spread, where normal matches within a point.)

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
from scipy.stats import norm

from src import storage
from src.ingest import fetch_live_odds

BASKETBALL_DIR = Path(__file__).resolve().parents[1]
LEDGER_FILE = BASKETBALL_DIR / "data" / "raw" / "ou_picks.csv"
LEDGER_OBJECT = "ou_picks.csv"
LEDGER_COLUMNS = ["game_id", "date", "home", "away", "total", "pick", "line_utc", "model_total", "p_over"]
TOTAL_SD = 18.7          # spread of the model's misses on total points; total_sd() measures it from the games
MIN_GAMES_FOR_SD = 300   # fewer graded games than this: use TOTAL_SD


def missing(value) -> bool:
    return value is None or (isinstance(value, float) and math.isnan(value))


def total_sd(table: pd.DataFrame, warmup_seasons: int = 1) -> float:
    """The standard deviation of (real total - predicted total) over `table` (backtest.build_table()'s
    result), leaving out the first seasons, where the ratings are still being learned."""
    later = table[~table["season"].isin(sorted(table["season"].unique())[:warmup_seasons])]
    misses = (later["home_pts"] + later["away_pts"]) - (later["predicted_home_pts"] + later["predicted_away_pts"])
    misses = misses.dropna()
    return float(misses.std()) if len(misses) >= MIN_GAMES_FOR_SD else TOTAL_SD


def p_over(model_total, line, sd: float = TOTAL_SD) -> float | None:
    """The chance the game goes over `line`, with the real total normal around `model_total`."""
    if missing(model_total) or missing(line):
        return None
    return float(1 - norm.cdf((line - model_total) / sd))


def pick(model_total, line, sd: float = TOTAL_SD) -> str | None:
    """'over' if P(over) is above 50%, 'under' if below, None if exactly 50% (or unknown)."""
    chance = p_over(model_total, line, sd)
    if chance is None or chance == 0.5:
        return None
    return "over" if chance > 0.5 else "under"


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
            private = game.get("private", {})
            fresh.append({"game_id": game["game_id"], "date": key[0], "home": key[1], "away": key[2],
                          "total": total, "pick": game["ou"], "line_utc": retrieved,
                          "model_total": private.get("model_total"), "p_over": private.get("p_over")})
    combined = pd.concat([ledger.reindex(columns=LEDGER_COLUMNS), pd.DataFrame(fresh, columns=LEDGER_COLUMNS)],
                         ignore_index=True)
    combined = combined.sort_values(["game_id", "line_utc"]).drop_duplicates("game_id", keep="last")
    return combined.sort_values(["date", "game_id"]).reset_index(drop=True)


def empty_ledger() -> pd.DataFrame:
    return pd.DataFrame(columns=LEDGER_COLUMNS)


def parse_ledger(text: str) -> pd.DataFrame:
    ledger = pd.read_csv(io.StringIO(text), dtype={"game_id": str, "date": str, "line_utc": str})
    return ledger.reindex(columns=LEDGER_COLUMNS) if len(ledger.columns) else empty_ledger()   # older ledgers lack p_over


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
