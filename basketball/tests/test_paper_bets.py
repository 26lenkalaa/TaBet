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
