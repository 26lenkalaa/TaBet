"""Paper betting and backtest scores for the NBA "How it works" page (site/basketball-how.html).

Imaginary money, descriptive only: nothing here feeds a forecast.

Every season is replayed with each model (v1 to v4, as in backtest.py: each forecast made using only the games
before it). Then imaginary money is bet at the closing moneylines (odds.csv, from Kaggle; the bookmaker's
margin is included) under a few staking rules (STRATEGIES). Each season starts again from $100. Bets on the
same day share that morning's bankroll, the way a bettor would place a night's bets before any of them settle.
A yardstick that ignores the models bets on the bookmaker's favorite.

The file also carries the backtest scores (Brier score, log loss, margin error, winners picked) per model and
per season, next to the market's.

This season has no closing odds yet, so it is bet at the last prices our odds job saved before each tip-off
(the median moneyline of US bookmakers, from The Odds API, in the private bucket; snapshots start on
2026-12-03). Those prices stay private: only totals reach the page, and the bankroll is shown week by week,
because a night with a single bet would give its price away. The snapshots are cached in
basketball/data/raw/odds_snapshots/, which git ignores.

Run from the repo root, after db.py and build_availability.py (v4 comes from missing_players.csv):

    python3 basketball/src/paper_bets.py

It writes site/data/basketball-paper.json. The daily refresh (scripts/refresh_site.sh) runs it so this
season's record grows; without bucket access (SUPABASE_URL and SUPABASE_SECRET_KEY) this season is left out.
"""

from __future__ import annotations

import argparse
import json
import math
import sys
from datetime import datetime, timezone
from pathlib import Path

import pandas as pd
from dotenv import load_dotenv

BASKETBALL_DIR = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(BASKETBALL_DIR))

from src import backtest, build_availability, db, market, storage  # noqa: E402
from src.ingest import fetch_live_odds  # noqa: E402
from src.ingest.fetch_games import RAW_DIR  # noqa: E402
from src.models import availability  # noqa: E402

OUTPUT = BASKETBALL_DIR.parent / "site" / "data" / "basketball-paper.json"
SNAPSHOT_PREFIX = "snapshots/"                  # where the odds job saves each run, in the private bucket
SNAPSHOT_CACHE = RAW_DIR / "odds_snapshots"     # local copies (ignored by git)

START = 100.0       # each season's bankroll, in imaginary dollars
FRACTION = 0.02     # share of the bankroll on each bet, for the flat rules (about 1,300 games a season)
KELLY = 0.25        # quarter Kelly
KELLY_CAP = 0.05    # ... but never more than 5% of the bankroll on one game
MIN_EDGE = 0.05     # for "value5"

# staking rule -> (label, one line for the page)
STRATEGIES = {
    "favorite": ("Back our favorite", "2% of the bankroll on the team we give the better chance, every game."),
    "value": ("Value bets", "2% on the team where our chance × the price is above 1. No edge, no bet."),
    "value5": ("Value, 5% edge", "2% on the team with the biggest edge, only when that edge is at least 5%."),
    "kelly25": ("Quarter Kelly", "Value bets only, staking 0.25 × edge ÷ (price − 1) of the bankroll, at most 5% a game."),
}
MARKET = ("Market favorite", "2% on the bookmaker's favorite, every game. It ignores our models: the yardstick.")

# model name in backtest.MODELS -> (label, what it adds)
MODELS = {
    "elo": ("Elo (v1)", "Wins and losses, with home court"),
    "efficiency": ("Efficiency (v2)", "Offense, defense and pace per 100 possessions"),
    "situational": ("Situational (v3)", "v2 plus rest, back-to-backs and travel"),
    "availability": ("Availability (v4)", "v3 plus the players who are missing"),
}


def decimal_odds(moneyline: float) -> float:
    """American moneyline -> decimal price (stake included): -200 -> 1.5, +170 -> 2.7. NaN if missing."""
    if moneyline is None or not math.isfinite(moneyline) or moneyline == 0:
        return float("nan")
    return 1 + moneyline / 100 if moneyline > 0 else 1 + 100 / -moneyline


def choose(p_home: float, prices: tuple[float, float], rule: str) -> tuple[int | None, float]:
    """(side, share of the bankroll) for one game: side 0 is home, 1 away, None no bet."""
    p = (p_home, 1 - p_home)
    edge = [p[i] * prices[i] - 1 for i in (0, 1)]
    if rule == "favorite":
        return (0 if p_home >= 0.5 else 1), FRACTION
    if rule == "market":
        return (0 if prices[0] <= prices[1] else 1), FRACTION
    side = 0 if edge[0] >= edge[1] else 1
    if edge[side] <= (MIN_EDGE if rule == "value5" else 0.0):
        return None, 0.0
    if rule == "kelly25":
        return side, min(KELLY * edge[side] / (prices[side] - 1), KELLY_CAP)
    return side, FRACTION


def settle(games: pd.DataFrame, rule: str, weekly: bool = False) -> dict:
    """One season's bets under `rule`. `games`: date, p_home, home_price, away_price, home_won, in date order.

    Returns the season's numbers and the bankroll at the end of each day. flat_staked and flat_profit are
    the same bets with stakes that don't compound (the share of a $100 bankroll that never changes), so
    seasons and rules can be compared without one lucky run dominating. weekly: the bankroll at the end of
    each week (Monday to Sunday) instead of each day."""
    bank, path = START, []
    bets = won = 0
    staked = profit = flat_staked = flat_profit = 0.0
    days = list(games.groupby("date", sort=True))
    for n, (date, day) in enumerate(days):
        base, change = bank, 0.0     # the night's stakes all come from the morning's bankroll
        for g in day.itertuples(index=False):
            prices = (g.home_price, g.away_price)
            if not (math.isfinite(prices[0]) and math.isfinite(prices[1])):
                continue
            side, share = choose(g.p_home, prices, rule)
            if side is None or share <= 0:
                continue
            stake = base * share
            hit = (side == 0) == bool(g.home_won)
            pnl = stake * (prices[side] - 1) if hit else -stake
            flat = START * share
            flat_staked += flat
            flat_profit += flat * (prices[side] - 1) if hit else -flat
            bets += 1
            won += hit
            staked += stake
            change += pnl
        bank = max(bank + change, 0.0)
        profit = bank - START
        week_ends = n == len(days) - 1 or pd.Timestamp(days[n + 1][0]).isocalendar()[:2] != pd.Timestamp(date).isocalendar()[:2]
        if not weekly or week_ends:
            path.append(round(bank, 2))
    return {"bankroll": round(bank, 2), "bets": bets, "won": won, "staked": round(staked, 2),
            "roi": round(profit / staked, 4) if staked else None,
            "flat_staked": round(flat_staked, 2), "flat_profit": round(flat_profit, 2), "path": path}


def scores(t: pd.DataFrame, prob: str, margin: str) -> dict:
    """Brier score, log loss, margin error and share of winners picked, on the games in `t`."""
    y = t["home_won"].astype(float)
    p = t[prob].astype(float)
    lined = t.dropna(subset=[margin])
    return {
        "games": int(len(t)),
        "brier": round(backtest.brier_score(p, y), 4),
        "logloss": round(backtest.log_loss(p, y), 4),
        "margin_err": round(backtest.margin_error(lined[margin], lined["margin"]), 2) if len(lined) else None,
        "winners": round(float(((p >= 0.5) == (y == 1)).mean()), 4),
    }


def saved_prices(cache_dir: Path = SNAPSHOT_CACHE, names=None, get=None) -> pd.DataFrame | None:
    """The last moneylines the odds job saved before each game's tip-off: date (US Eastern), home, away,
    home_ml, away_ml, retrieved_utc. Downloads the snapshots not cached yet. None if there are none (or no
    bucket access and nothing cached). `names` and `get` replace the bucket in tests."""
    if names is None and storage.configured():
        names = storage.list_names(fetch_live_odds.BUCKET, SNAPSHOT_PREFIX)
        get = lambda name: storage.get(fetch_live_odds.BUCKET, SNAPSHOT_PREFIX + name)   # noqa: E731
    cache_dir.mkdir(parents=True, exist_ok=True)
    for name in names or []:
        if not (cache_dir / name).exists():
            (cache_dir / name).write_bytes(get(name))
    files = sorted(cache_dir.glob("*.csv"))
    if not files:
        return None
    snaps = pd.concat([pd.read_csv(file, dtype={"game_id": str}) for file in files], ignore_index=True)
    snaps = snaps.dropna(subset=["home_ml", "away_ml"])
    before = pd.to_datetime(snaps["retrieved_utc"], utc=True) < pd.to_datetime(snaps["commence_utc"], utc=True)
    snaps = snaps[before].sort_values("retrieved_utc").drop_duplicates(["date", "home", "away"], keep="last")
    return snaps[["date", "home", "away", "home_ml", "away_ml", "retrieved_utc"]].reset_index(drop=True)


def live_season(tables: dict[str, pd.DataFrame], prices: pd.DataFrame | None) -> dict | None:
    """This season's paper bets at our saved prices (see the module docstring), week by week, and how the
    models and those prices scored on the same games. None if no game of this season has a saved price."""
    if prices is None or prices.empty:
        return None
    first = next(iter(tables.values()))
    season = max(first["season"])
    games = first[first["season"] == season][["game_id", "date", "home", "away"]]
    priced = games.merge(prices, on=["date", "home", "away"], how="inner")
    if priced.empty:
        return None
    priced = priced.assign(home_price=priced["home_ml"].map(decimal_odds), away_price=priced["away_ml"].map(decimal_odds),
                           market_p=[market.moneylines_to_probs(h, a)[0] for h, a in zip(priced["home_ml"], priced["away_ml"])])
    columns = ["game_id", "home_price", "away_price", "market_p"]

    def with_prices(t: pd.DataFrame) -> pd.DataFrame:
        return t.drop(columns=["home_price", "away_price"], errors="ignore").merge(priced[columns], on="game_id").sort_values(["date", "game_id"])

    graded = {k: with_prices(t) for k, t in tables.items()}
    any_t = next(iter(graded.values()))
    y = any_t["home_won"].astype(float)
    out = {
        "season": season, "games": int(len(any_t)),
        "first_day": str(any_t["date"].min()), "last_day": str(any_t["date"].max()),
        "brier": {k: round(backtest.brier_score(t["home_win_prob"], t["home_won"].astype(float)), 4) for k, t in graded.items()},
        "paper": {k: {rule: settle(t.rename(columns={"home_win_prob": "p_home"}), rule, weekly=True) for rule in STRATEGIES}
                  for k, t in graded.items()},
        "market": settle(any_t.assign(p_home=any_t["market_p"]), "market", weekly=True),
    }
    out["brier"]["market"] = round(backtest.brier_score(any_t["market_p"], y), 4)
    return out


def model_tables(games: pd.DataFrame, odds: pd.DataFrame, missing: pd.DataFrame | None) -> dict[str, pd.DataFrame]:
    """backtest.build_table() for every model; v4 from v3 and the missing-players table, as the site does."""
    tables = {}
    for k in MODELS:
        if k == "availability":
            if missing is None:
                continue
            tables[k], _ = availability.apply(tables["situational"], missing)
        else:
            tables[k] = backtest.build_table(games, odds, k)
        tables[k].attrs.clear()   # the fitted model: pandas would deep-copy it on every slice
    return tables


def build(tables: dict[str, pd.DataFrame], warmup_seasons: int = backtest.WARMUP_SEASONS,
          live: dict | None = None) -> dict:
    """The page's data from backtest.build_table() results (one per model, same games)."""
    first = next(iter(tables.values()))
    seasons_all = sorted(first["season"].unique())[warmup_seasons:]
    priced = first[first["season"].isin(seasons_all)].dropna(subset=["home_ml", "away_ml", "market_home_win_prob"])
    seasons = sorted(priced["season"].unique())
    ids = set(priced["game_id"])

    def graded(t: pd.DataFrame) -> pd.DataFrame:
        t = t[t["game_id"].isin(ids)].sort_values(["date", "game_id"])
        return t.assign(home_price=t["home_ml"].map(decimal_odds), away_price=t["away_ml"].map(decimal_odds))

    market_t = graded(first)
    out = {
        "built": datetime.now(timezone.utc).strftime("%Y-%m-%d"),
        "seasons": seasons, "start": START,
        "first_day": {s: str(market_t.loc[market_t["season"] == s, "date"].min()) for s in seasons},
        "last_day": {s: str(market_t.loc[market_t["season"] == s, "date"].max()) for s in seasons},
        "models": [{"key": k, "label": MODELS[k][0], "adds": MODELS[k][1], "version": backtest.MODELS[k][0]}
                   for k in tables],
        "strategies": [{"key": k, "label": v[0], "rule": v[1]} for k, v in STRATEGIES.items()],
        "market_strategy": {"key": "market", "label": MARKET[0], "rule": MARKET[1]},
        "backtest": {"overall": [], "by_season": {}},
        "paper": {}, "market": {}, "live": live,
    }

    # backtest scores: regular season and playoffs over every graded season, and each season's regular season
    for part, mask in (("regular", lambda t: t["part"] == "regular"), ("playoffs", lambda t: t["part"] != "regular")):
        for k, t in tables.items():
            g = graded(t)
            out["backtest"]["overall"].append({"part": part, "model": k, **scores(g[mask(g)], "home_win_prob", "predicted_margin")})
        out["backtest"]["overall"].append({"part": part, "model": "market",
                                           **scores(market_t[mask(market_t)], "market_home_win_prob", "market_margin")})
    for s in seasons:
        reg = lambda t: t[(t["season"] == s) & (t["part"] == "regular")]
        row = {k: scores(reg(graded(t)), "home_win_prob", "predicted_margin") for k, t in tables.items()}
        row["market"] = scores(reg(market_t), "market_home_win_prob", "market_margin")
        out["backtest"]["by_season"][s] = row

    # paper betting
    for k, t in tables.items():
        g = graded(t).rename(columns={"home_win_prob": "p_home"})
        out["paper"][k] = {rule: {s: settle(g[g["season"] == s], rule) for s in seasons} for rule in STRATEGIES}
    m = market_t.rename(columns={"market_home_win_prob": "p_home"})
    out["market"] = {s: settle(m[m["season"] == s], "market") for s in seasons}
    return out


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Paper betting and backtest scores for the NBA How it works page.")
    parser.add_argument("--db", type=Path, default=db.DB_FILE, help="database file built by db.py")
    parser.add_argument("--missing", type=Path, default=build_availability.MISSING_FILE,
                        help="build_availability.py's missing-players table, for v4")
    parser.add_argument("--output", type=Path, default=OUTPUT, help="where to write the JSON")
    parser.add_argument("--no-live", action="store_true", help="leave this season out (no bucket access needed)")
    args = parser.parse_args(argv)
    load_dotenv(BASKETBALL_DIR / ".env")
    try:
        engine = db.connect(args.db, must_exist=True)
    except FileNotFoundError as error:
        print(f"Error: {error}", file=sys.stderr)
        return 1
    missing = build_availability.read_missing(args.missing)
    if missing is None:
        print(f"Note: v4 left out: {args.missing} not found. Run build_availability.py first.", file=sys.stderr)
    tables = model_tables(db.read_games(engine, possessions=True), db.read_odds(engine), missing)

    prices = None
    if not args.no_live:
        try:
            prices = saved_prices()
        except OSError as error:
            print(f"Note: this season left out: {error}", file=sys.stderr)
    data = build(tables, live=live_season(tables, prices))
    if not data["seasons"]:
        print("Error: no season has moneylines to bet on. Check the odds table.", file=sys.stderr)
        return 1
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(data, separators=(",", ":"), allow_nan=False) + "\n", encoding="utf-8")

    last = data["seasons"][-1]
    print(f"Wrote {args.output} ({len(data['seasons'])} seasons, {data['seasons'][0]} to {last})")
    print(f"Bankroll at the end of {last}, from ${START:.0f}:")
    for k in tables:
        line = ", ".join(f"{STRATEGIES[r][0]} ${data['paper'][k][r][last]['bankroll']:.2f}" for r in STRATEGIES)
        print(f"  {MODELS[k][0]}: {line}")
    print(f"  {MARKET[0]}: ${data['market'][last]['bankroll']:.2f}")
    live = data["live"]
    if live:
        print(f"This season at our saved prices: {live['games']} games, {live['first_day']} to {live['last_day']}")
    else:
        print("This season: no saved prices (no bucket access, or no snapshots yet).")
    return 0


if __name__ == "__main__":
    sys.exit(main())
