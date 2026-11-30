"""Download the current NBA odds from The Odds API (https://the-odds-api.com).

fetch_odds.py reads historical closing lines from Kaggle files. This script gets
the lines on offer right now for the games still to come: moneylines, spreads
and totals from US bookmakers, one call per run.

The key comes from ODDS_API_KEY in the environment or in basketball/.env (see
basketball/.env.example). A call with three markets and one region costs 3
credits; the free plan has 500 a month. Each run prints how many are left.

It writes basketball/data/raw/live_odds.csv (one row per upcoming game: the
median line across bookmakers) and appends the same rows to
live_odds_history.csv, so lines can be followed as they move. Both files stay
in data/raw/, which git ignores: The Odds API's terms do not allow publishing
its data. If basketball/data/raw/schedule.csv exists (fetch_schedule.py), each
game also gets its NBA.com game id.

The scheduled GitHub Actions job (.github/workflows/basketball-odds.yml) runs it
with --upload, which also saves each run to a private Supabase bucket. To copy
that job's latest odds to your machine without spending credits:

    python3 basketball/src/ingest/fetch_live_odds.py --from-bucket
"""

from __future__ import annotations

import argparse
import json
import os
import statistics
import sys
import urllib.error
import urllib.parse
import urllib.request
from pathlib import Path
from typing import Any, Callable

import pandas as pd
from dotenv import load_dotenv

BASKETBALL_DIR = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(BASKETBALL_DIR))

from src import market, storage

API_URL = "https://api.the-odds-api.com/v4/sports/basketball_nba/odds/"
API_QUERY = {"regions": "us", "markets": "h2h,spreads,totals", "oddsFormat": "american", "dateFormat": "iso"}
TIMEOUT_SECONDS = 30
CREDIT_HEADERS = ("x-requests-remaining", "x-requests-used", "x-requests-last")

LIVE_ODDS_FILE = BASKETBALL_DIR / "data" / "raw" / "live_odds.csv"
HISTORY_FILE = BASKETBALL_DIR / "data" / "raw" / "live_odds_history.csv"
SCHEDULE_FILE = BASKETBALL_DIR / "data" / "raw" / "schedule.csv"
BUCKET = "basketball-odds"           # private Supabase bucket the scheduled job writes to
LATEST_OBJECT = "latest.csv"

NBA_TIMEZONE = "America/New_York"   # NBA.com dates games by US Eastern time
COLUMNS = ["event_id", "game_id", "date", "commence_utc", "home", "away", "spread", "total",
           "home_ml", "away_ml", "market_home_win_prob", "n_books",
           "last_update_utc", "retrieved_utc"]

Download = Callable[[str], tuple[bytes, dict[str, str]]]


def now() -> pd.Timestamp:
    return pd.Timestamp.now(tz="UTC")


def api_key() -> str | None:
    """ODDS_API_KEY from the environment or basketball/.env. Never printed."""
    load_dotenv(BASKETBALL_DIR / ".env")
    return os.environ.get("ODDS_API_KEY", "").strip() or None


def download(key: str) -> tuple[bytes, dict[str, str]]:
    """One call to The Odds API: the response body and its credit headers."""
    url = API_URL + "?" + urllib.parse.urlencode({"apiKey": key, **API_QUERY})
    request = urllib.request.Request(url, headers={"User-Agent": "tabet-basketball"})
    try:
        with urllib.request.urlopen(request, timeout=TIMEOUT_SECONDS) as response:
            headers = {name: response.headers.get(name, "") for name in CREDIT_HEADERS}
            return response.read(), headers
    except urllib.error.HTTPError as error:   # the key is in the URL, so never show the URL
        detail = {401: " (the key is wrong)", 429:
                  " (out of credits, or too many calls)"}.get(error.code, "")
        raise OSError(f"The Odds API answered HTTP {error.code} {error.reason}{detail}") from None
    except urllib.error.URLError as error:
        raise OSError(f"Could not reach The Odds API: {error.reason}") from None

def median_or_none(values: list[float]) -> float | None:
    return float(statistics.median(values)) if values else None

def median_moneyline(prices: list[float]) -> float | None:
    """The median American price, taken on probabilities so -110 and +105 average sensibly."""
    probs = [market.moneyline_to_prob(price) for price in prices if abs(price) >= 100]
    if not probs:
        return None
    return round(market.prob_to_moneyline(statistics.median(probs)), 1)

def summarize_event(event: dict[str, Any]) -> dict[str, Any]:
    """One event from the API -> one row: the median of each line over the bookmakers quoting it."""
    home_name, away_name = event["home_team"], event["away_team"]
    spreads, totals, home_prices, away_prices, updates = [], [], [], [], []
    books = 0
    for bookmaker in event.get("bookmakers") or []:
        quoted = False
        for book_market in bookmaker.get("markets") or []:
            outcomes = {outcome.get("name"): outcome for outcome
                        in book_market.get("outcomes") or []}
            key = book_market.get("key")
            if key == "h2h" and home_name in outcomes and away_name in outcomes:
                home_prices.append(float(outcomes[home_name]["price"]))
                away_prices.append(float(outcomes[away_name]["price"]))
                quoted = True
            elif key == "spreads" and outcomes.get(home_name, {}).get("point") is not None:
                spreads.append(float(outcomes[home_name]["point"]))   # the home team's line, like market.py
                quoted = True
            elif key == "totals" and outcomes.get("Over", {}).get("point") is not None:
                totals.append(float(outcomes["Over"]["point"]))
                quoted = True
        if quoted:
            books += 1
            if bookmaker.get("last_update"):
                updates.append(bookmaker["last_update"])

    home_ml, away_ml = median_moneyline(home_prices), median_moneyline(away_prices)
    home_prob = None
    if home_ml is not None and away_ml is not None:
        home_prob = round(market.moneylines_to_probs(home_ml, away_ml)[0], 4)
    commence = pd.Timestamp(event["commence_time"]).tz_convert("UTC")
    return {
        "event_id": event["id"],
        "date": commence.tz_convert(NBA_TIMEZONE).strftime("%Y-%m-%d"),
        "commence_utc": commence.strftime("%Y-%m-%dT%H:%M:%SZ"),
        "home": market.team_abbreviation(home_name),
        "away": market.team_abbreviation(away_name),
        "spread": median_or_none(spreads),
        "total": median_or_none(totals),
        "home_ml": home_ml,
        "away_ml": away_ml,
        "market_home_win_prob": home_prob,
        "n_books": books,
        "last_update_utc": max(updates) if updates else None,
    }


def parse(body: bytes, retrieved: pd.Timestamp, include_started: bool = False) -> pd.DataFrame:
    """The API's response -> one row per game, soonest first. Games under way are left out by default,
    since their odds are in-play prices, not pre-game lines."""
    events = json.loads(body.decode("utf-8") or "[]")
    if not isinstance(events, list):
        raise ValueError(f"Unexpected response from The Odds API: {str(events)[:200]}")
    rows = [summarize_event(event) for event in events]
    table = pd.DataFrame(rows, columns=[column for column in COLUMNS if column not in ("game_id", "retrieved_utc")])
    if not include_started and len(table):
        table = table[pd.to_datetime(table["commence_utc"], utc=True) > retrieved]
    table = table.assign(retrieved_utc=retrieved.strftime("%Y-%m-%dT%H:%M:%SZ"))
    return table.sort_values(["commence_utc", "home"]).reset_index(drop=True)


def attach_game_ids(odds: pd.DataFrame, schedule: pd.DataFrame | None) -> pd.DataFrame:
    """Add NBA.com's game id, matched on date and teams. Empty where the schedule has no such game."""
    odds = odds.copy()
    if schedule is None or odds.empty:
        odds["game_id"] = None
    else:
        ids = schedule[["date", "home", "away", "game_id"]].astype({"game_id": str}).drop_duplicates(
            ["date", "home", "away"])
        odds = odds.merge(ids, on=["date", "home", "away"], how="left")
    return odds[COLUMNS]


def fetch(key: str, retrieved: pd.Timestamp | None = None, download: Download = download,
          schedule: pd.DataFrame | None = None) -> tuple[pd.DataFrame, dict[str, str]]:
    """Download and summarize the current odds: (one row per upcoming game, credit headers)."""
    retrieved = retrieved if retrieved is not None else now()
    body, headers = download(key)
    return attach_game_ids(parse(body, retrieved), schedule), headers


def read_latest(file: Path = LIVE_ODDS_FILE) -> pd.DataFrame:
    """The odds file this script writes, with the columns typed (empty strings and NaN -> missing)."""
    return pd.read_csv(file, dtype={"event_id": str, "game_id": str, "date": str})


def upload(odds: pd.DataFrame, retrieved: pd.Timestamp, bucket: str = BUCKET) -> list[str]:
    """Save the latest odds to the private bucket, and this run's snapshot next to the earlier ones."""
    data = odds.to_csv(index=False).encode()
    storage.ensure_bucket(bucket)
    return [storage.put(bucket, LATEST_OBJECT, data),
            storage.put(bucket, f"snapshots/{retrieved.strftime('%Y-%m-%dT%H%MZ')}.csv", data)]


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Download the current NBA odds from The Odds API.")
    parser.add_argument("--output", type=Path, default=LIVE_ODDS_FILE, help="where to write the latest odds")
    parser.add_argument("--history", type=Path, default=HISTORY_FILE, help="file every run appends to")
    parser.add_argument("--schedule", type=Path, default=SCHEDULE_FILE, help="schedule from fetch_schedule.py")
    parser.add_argument("--upload", action="store_true",
                        help="also save the odds to the private Supabase bucket (what the scheduled job does)")
    parser.add_argument("--from-bucket", action="store_true",
                        help="copy the scheduled job's latest odds from the bucket instead of calling the API")
    args = parser.parse_args(argv)
    load_dotenv(BASKETBALL_DIR / ".env")

    if (args.upload or args.from_bucket) and not storage.configured():
        print("Error: SUPABASE_URL and SUPABASE_SECRET_KEY must be set to use the bucket.", file=sys.stderr)
        return 1
    if args.from_bucket:
        try:
            data = storage.get(BUCKET, LATEST_OBJECT)
        except OSError as error:
            print(f"Error: {error}", file=sys.stderr)
            return 1
        args.output.parent.mkdir(parents=True, exist_ok=True)
        args.output.write_bytes(data)
        latest = read_latest(args.output)
        retrieved = latest["retrieved_utc"].iloc[0] if len(latest) else "unknown"
        print(f"Copied odds for {len(latest)} games (retrieved {retrieved}) to {args.output}")
        return 0

    key = api_key()
    if not key:
        print("Error: ODDS_API_KEY is not set. Add it to basketball/.env (see .env.example).", file=sys.stderr)
        return 1
    schedule = pd.read_csv(args.schedule, dtype={"game_id": str}) if args.schedule.exists() else None
    retrieved = now()
    try:
        odds, headers = fetch(key, retrieved, download=download, schedule=schedule)
    except (OSError, ValueError) as error:
        print(f"Error: {error}", file=sys.stderr)
        return 1

    args.output.parent.mkdir(parents=True, exist_ok=True)
    odds.to_csv(args.output, index=False)
    if len(odds):
        odds.to_csv(args.history, mode="a", header=not args.history.exists(), index=False)
    print(f"Wrote odds for {len(odds)} upcoming games to {args.output}")
    if headers.get("x-requests-remaining"):
        print(f"Credits: {headers['x-requests-last'] or '?'} used by this call, "
              f"{headers['x-requests-remaining']} left this month")
    if args.upload:
        try:
            for location in upload(odds, retrieved):
                print(f"Saved {location}")
        except OSError as error:
            print(f"Error: {error}", file=sys.stderr)
            return 1
    if len(odds):
        shown = odds[["date", "away", "home", "spread", "total", "away_ml", "home_ml", "n_books"]]
        print("\n" + shown.to_string(index=False))
    if schedule is not None and odds["game_id"].isna().any():
        print(f"\n{odds['game_id'].isna().sum()} games are not in {args.schedule.name}; "
              "run fetch_schedule.py to refresh it.")
    return 0


if __name__ == "__main__":
    sys.exit(main())
