"""Offline tests for paper_bets.py: imaginary bets on made-up games."""

import sys
from pathlib import Path

import pandas as pd
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))   # the basketball/ folder

from src import backtest, paper_bets  # noqa: E402
from test_availability import games_and_players  # noqa: E402


def test_moneylines_become_decimal_prices():
    assert paper_bets.decimal_odds(-200) == pytest.approx(1.5)
    assert paper_bets.decimal_odds(170) == pytest.approx(2.7)
    assert paper_bets.decimal_odds(float("nan")) != paper_bets.decimal_odds(float("nan"))   # NaN: no price


def test_each_rule_picks_a_side_and_a_stake():
    prices = (1.5, 2.7)                     # the market makes home the favorite (about 64%)
    assert paper_bets.choose(0.55, prices, "favorite") == (0, paper_bets.FRACTION)
    assert paper_bets.choose(0.55, prices, "market") == (0, paper_bets.FRACTION)
    side, share = paper_bets.choose(0.55, prices, "value")      # away: 0.45 x 2.7 = 1.215, an edge of 21.5%
    assert side == 1 and share == paper_bets.FRACTION
    assert paper_bets.choose(0.62, prices, "value5") == (None, 0.0)   # away edge 2.6%, home edge negative
    side, share = paper_bets.choose(0.45, prices, "kelly25")
    assert side == 1 and share == pytest.approx(paper_bets.KELLY_CAP)   # 0.25 x 0.485 / 1.7 = 7%, capped at 5%


def test_a_night_of_bets_comes_out_of_the_morning_bankroll():
    games = pd.DataFrame({"date": ["2025-01-01", "2025-01-01", "2025-01-02"], "p_home": [0.6, 0.6, 0.6],
                          "home_price": [2.0, 2.0, 2.0], "away_price": [2.0, 2.0, 2.0], "home_won": [1, 0, 1]})
    run = paper_bets.settle(games, "favorite")
    # night 1: two $2 bets from $100, one wins $2 and one loses $2; night 2: $2 on $100, wins $2
    assert run["path"] == [100.0, 102.0]
    assert (run["bets"], run["won"], run["bankroll"]) == (3, 2, 102.0)
    assert run["flat_staked"] == pytest.approx(6.0) and run["flat_profit"] == pytest.approx(2.0)


def test_games_without_prices_are_not_bet():
    games = pd.DataFrame({"date": ["2025-01-01"], "p_home": [0.6], "home_price": [float("nan")],
                          "away_price": [2.0], "home_won": [1]})
    assert paper_bets.settle(games, "favorite")["bets"] == 0


def test_the_page_data_has_every_model_rule_and_graded_season():
    games, players = games_and_players(n_games=14, season_break=8, star_out=(12,))
    odds = pd.DataFrame({"game_id": games["game_id"], "spread_close": -6.0, "total_close": 210.5,
                         "home_ml": -240, "away_ml": 200})
    tables = {k: backtest.build_table(games, odds, k, players) for k in paper_bets.MODELS}
    data = paper_bets.build(tables)
    assert data["seasons"] == ["2019-20"]                     # the first season is the warm-up
    assert [m["key"] for m in data["models"]] == list(paper_bets.MODELS)
    assert set(data["paper"]["availability"]) == set(paper_bets.STRATEGIES)
    run = data["paper"]["elo"]["favorite"]["2019-20"]
    assert run["bets"] == 7 and len(run["path"]) == 7         # one bet a night, every game priced
    parts = {(r["part"], r["model"]) for r in data["backtest"]["overall"]}
    assert ("regular", "market") in parts and ("regular", "availability") in parts
    assert set(data["backtest"]["by_season"]["2019-20"]) == set(paper_bets.MODELS) | {"market"}


def test_the_weekly_bankroll_keeps_only_each_weeks_last_night():
    dates = ["2026-12-03", "2026-12-04", "2026-12-08"]          # Thu and Fri, then the next Tuesday
    games = pd.DataFrame({"date": dates, "p_home": 0.6, "home_price": 2.0, "away_price": 2.0, "home_won": [1, 1, 0]})
    assert paper_bets.settle(games, "favorite")["path"] == [102.0, 104.04, 101.96]
    assert paper_bets.settle(games, "favorite", weekly=True)["path"] == [104.04, 101.96]


def snapshot(retrieved, commence, home_ml):
    return pd.DataFrame([{"event_id": "e", "game_id": None, "date": "2019-11-02", "commence_utc": commence,
                          "home": "BOS", "away": "NYK", "spread": -3, "total": 220, "home_ml": home_ml, "away_ml": 120,
                          "market_home_win_prob": 0.55, "n_books": 9, "last_update_utc": retrieved,
                          "retrieved_utc": retrieved}]).to_csv(index=False).encode()


def test_saved_prices_are_the_last_snapshot_before_tip_off_and_are_cached(tmp_path):
    bucket = {"a.csv": snapshot("2019-11-02T15:00:00Z", "2019-11-03T00:00:00Z", -150),
              "b.csv": snapshot("2019-11-02T22:00:00Z", "2019-11-03T00:00:00Z", -170),
              "c.csv": snapshot("2019-11-03T01:00:00Z", "2019-11-03T00:00:00Z", -900)}   # after tip-off: ignored
    asked = []
    get = lambda name: asked.append(name) or bucket[name]   # noqa: E731
    prices = paper_bets.saved_prices(tmp_path, list(bucket), get)
    assert list(prices["home_ml"]) == [-170]
    paper_bets.saved_prices(tmp_path, list(bucket), get)
    assert sorted(asked) == ["a.csv", "b.csv", "c.csv"]       # the second run reads the cache only
    assert paper_bets.saved_prices(tmp_path / "empty", [], None) is None


def test_this_season_is_bet_at_the_saved_prices_and_v4_comes_from_the_missing_table():
    from src import build_availability
    from src.models import availability
    games, players = games_and_players(n_games=14, season_break=8, star_out=(12,))
    odds = pd.DataFrame({"game_id": games["game_id"], "spread_close": -6.0, "total_close": 210.5,
                         "home_ml": -240, "away_ml": 200})
    missing, _ = build_availability.build(games, players)
    missing = missing.assign(home_missing=missing["home_missing"].str.split("; "), away_missing=missing["away_missing"].str.split("; "))
    tables = paper_bets.model_tables(games, odds, missing)
    rated, _ = availability.rate_games(games, players)
    assert list(tables["availability"]["home_win_prob"]) == pytest.approx(list(rated["home_win_prob"]), abs=1e-3)

    this_season = games[games["season"] == "2019-20"]
    prices = pd.DataFrame({"date": this_season["date"], "home": "BOS", "away": "NYK", "home_ml": -150, "away_ml": 130,
                           "retrieved_utc": "x"}).iloc[:5]
    live = paper_bets.live_season(tables, prices)
    assert (live["season"], live["games"]) == ("2019-20", 5)
    assert set(live["paper"]) == set(tables) and set(live["brier"]) == set(tables) | {"market"}
    assert live["market"]["bets"] == 5
    assert paper_bets.live_season(tables, None) is None
    assert paper_bets.build(tables, live=live)["live"] is live
