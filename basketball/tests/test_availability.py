"""Offline tests for the availability model (v4) and the player log downloader, with made-up games."""

import sys
from collections import deque
from types import SimpleNamespace
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))   # the basketball/ folder

from src import backtest_availability  # noqa: E402
from src.ingest import fetch_player_logs  # noqa: E402
from src.models import availability  # noqa: E402
from src.models.availability import PlayerForm, learn_effects, missing_value, rotation  # noqa: E402

BOS, NYK = 1, 2
STAR, ROLE, BENCH = 10, 11, 12          # BOS players
NYK_PLAYERS = [20, 21, 22]


def games_and_players(n_games=12, star_out=(), traded_after=None, season_break=None):
    """BOS v NYK every other day. The BOS star scores 30 a night, the role player 10, the bench player 2.
    star_out: game numbers (1-based) the star sits out. traded_after: from this game on the role player is
    on NYK. season_break: from this game on it is the next season."""
    games, players = [], []
    for n in range(1, n_games + 1):
        season = "2019-20" if season_break and n >= season_break else "2018-19"
        game_id, date = f"00218{n:05d}", f"2018-11-{n * 2:02d}" if not (season_break and n >= season_break) else f"2019-11-{n * 2:02d}"
        games.append({"game_id": game_id, "season": season, "date": date, "game_type": "regular", "is_playoffs": False,
                      "home_team_id": BOS, "home": "BOS", "away_team_id": NYK, "away": "NYK",
                      "home_pts": 110, "away_pts": 100, "home_possessions": 100.0, "away_possessions": 100.0})
        lineup = [(STAR, BOS, 36, 30), (ROLE, BOS, 30, 10), (BENCH, BOS, 10, 2)] + [(p, NYK, 30, 15) for p in NYK_PLAYERS]
        for player, team, minutes, pts in lineup:
            if player == STAR and n in star_out:
                continue
            if player == ROLE and traded_after and n >= traded_after:
                team = NYK
            players.append({"game_id": game_id, "date": date, "player_id": player, "player": f"P{player}",
                            "team_id": team, "season_id": "2" + season[:4], "min": minutes, "pts": pts,
                            "fgm": pts / 2.5, "fga": pts / 2.5 * 2, "ftm": 0, "fta": 0, "oreb": 1, "dreb": 4,
                            "ast": 3, "stl": 1, "blk": 0, "tov": 2, "pf": 2})
    return pd.DataFrame(games), pd.DataFrame(players)


def test_game_score_parts():
    row = pd.DataFrame([{"pts": 20, "fgm": 8, "fga": 16, "ftm": 4, "fta": 5, "oreb": 2, "dreb": 6, "ast": 5,
                         "stl": 2, "blk": 1, "tov": 3, "pf": 3}])
    parts = availability.game_score_parts(row).iloc[0]
    assert parts["off_gs"] == pytest.approx(20 + 3.2 - 11.2 - 0.4 + 1.4 + 3.5 - 3)
    assert parts["def_gs"] == pytest.approx(1.8 + 2 + 0.7 - 1.2)


def test_a_missing_regular_counts_against_his_team():
    games, players = games_and_players(star_out=(12,))
    table, forms, _ = missing_value(games, players, bench=(0.2, 0.05))
    last = table.iloc[-1]
    assert last["home_missing"] == ["P10"]
    assert last["home_off_missing"] > 5            # a 30-point scorer is well above a bench player
    assert last["away_off_missing"] == 0 and last["away_missing"] == []
    assert table.iloc[:-1]["home_missing"].map(len).sum() == 0
    assert forms[STAR].expected_minutes == pytest.approx(36)


def test_nobody_is_missing_before_the_rotation_is_known():
    games, players = games_and_players(star_out=(3,))
    table, _, _ = missing_value(games, players, bench=(0.2, 0.05))
    assert table.iloc[2]["home_missing"] == []      # only 2 earlier games: nobody is in the rotation yet


def test_a_traded_player_is_not_missing_for_his_old_team():
    games, players = games_and_players(traded_after=11)
    table, _, _ = missing_value(games, players, bench=(0.2, 0.05))
    assert table.iloc[-1]["home_missing"] == []     # he played for NYK in game 11, so not "missing" for BOS


def test_a_new_season_starts_without_a_rotation():
    games, players = games_and_players(n_games=14, star_out=(9,), season_break=8)
    table, _, _ = missing_value(games, players, bench=(0.2, 0.05))
    assert table.iloc[8]["home_missing"] == []      # second game of the new season


def test_rotation_needs_enough_recent_games():
    forms = {1: PlayerForm(team_id=BOS), 2: PlayerForm(team_id=BOS), 3: PlayerForm(team_id=NYK)}
    recent = deque([{1, 2, 3}] * 4 + [{1, 3}] * 2, maxlen=10)
    assert sorted(rotation(recent, forms, BOS)) == [1]     # 2 played only 4; 3 is NYK's now


def test_rates_start_at_bench_level_and_move_with_minutes():
    form = PlayerForm()
    assert form.rates((0.2, 0.05)) == pytest.approx((0.2, 0.05))
    for _ in range(30):
        form.add(SimpleNamespace(off_gs=24.0, def_gs=3.0, min=30.0, team_id=BOS))   # like an itertuples row
    off, _ = form.rates((0.2, 0.05))
    assert 0.6 < off < 0.8                           # toward 24/30 = 0.8, still a little pulled to the bench rate


def test_learn_effects_recovers_known_effects_and_waits_for_enough_games():
    rng = np.random.default_rng(1)
    rows = pd.DataFrame({"off_missing": rng.uniform(0, 20, 4000), "opp_def_missing": rng.uniform(0, 5, 4000)})
    rows["miss"] = -0.5 * rows["off_missing"] + 1.0 * rows["opp_def_missing"] + rng.normal(0, 10, 4000)
    effects = learn_effects(rows)
    assert effects["off_missing"] == pytest.approx(-0.5, abs=0.1)
    assert effects["opp_def_missing"] == pytest.approx(1.0, abs=0.3)
    assert learn_effects(rows.iloc[:100]) == {"off_missing": 0.0, "opp_def_missing": 0.0}


def test_the_first_season_is_plain_v3():
    games, players = games_and_players(star_out=(12,))
    rated, model = availability.rate_games(games, players)
    assert np.allclose(rated["predicted_margin"], rated["v3_margin"])   # nothing earlier to learn from
    assert set(model.effects) == set(availability.FEATURES)


def test_backtest_grades_both_models_on_the_same_games():
    games, players = games_and_players(n_games=14, season_break=8, star_out=(12,))
    rated, _ = availability.rate_games(games, players)
    odds = pd.DataFrame({"game_id": games["game_id"], "total_close": 205.5})
    table = backtest_availability.compare(rated, odds)
    assert list(table["part"])[:2] == ["2019-20", "all"]
    assert table.iloc[0]["games"] == 7
    assert "Brier v3" in backtest_availability.describe(table)


def test_player_log_files_and_checks(tmp_path):
    assert fetch_player_logs.raw_path("2024-25", "regular", tmp_path).name == "players_2024-25_regular.csv"
    (tmp_path / "players_2018-19_regular.csv").write_text("x")
    jobs = fetch_player_logs.plan(["2018-19", "2026-27"], ["regular", "playin"], force=False, now="2026-27", raw_dir=tmp_path)
    assert jobs == [("2026-27", "regular"), ("2026-27", "playin")]     # 2018-19 is on disk; no play-in before 2020-21
    good = pd.DataFrame({"PLAYER_ID": [1, 2], "PLAYER_NAME": ["a", "b"], "TEAM_ID": [1, 2], "GAME_ID": ["g", "g"],
                         "GAME_DATE": ["2026-11-01"] * 2, "MIN": [30, 30], "PTS": [10, 12]})
    fetch_player_logs.check(good, "2026-27", "regular")
    with pytest.raises(ValueError, match="both teams"):
        fetch_player_logs.check(good.assign(TEAM_ID=1), "2026-27", "regular")


def test_names_match_across_the_injury_report_and_the_box_scores():
    assert availability.name_key("Nikola Jokić") == availability.name_key("Nikola Jokic")
    assert availability.name_key("Ernest Udeh Jr.") == availability.name_key("Ernest Udeh")
    assert availability.name_key("Nae'Qwan Tomlin") == "nae qwan tomlin"


def test_upcoming_missing_weights_by_status():
    rotation_players = [{"name": "A One", "off": 10.0, "def": 2.0}, {"name": "B Two", "off": 4.0, "def": 1.0},
                        {"name": "C Three", "off": 3.0, "def": 1.0}]
    report = [{"player": "A One", "status": "Doubtful"}, {"player": "B Two", "status": "Probable"},
              {"player": "Not In Rotation", "status": "Out"}]
    off, defense, counted = availability.upcoming_missing(rotation_players, report)
    assert off == pytest.approx(0.75 * 10 + 0.1 * 4) and defense == pytest.approx(0.75 * 2 + 0.1 * 1)
    assert [c["name"] for c in counted] == ["A One", "B Two"]


def test_team_forms_lists_the_current_rotation(tmp_path):
    games, players = games_and_players()
    bench = (0.2, 0.05)
    _, forms, recent = missing_value(games, players, bench)
    teams = availability.team_forms(forms, recent, bench, {BOS: "BOS", NYK: "NYK"})
    assert [p["name"] for p in teams["BOS"]] == ["P10", "P11", "P12"]       # best first
    assert teams["BOS"][0]["minutes"] == pytest.approx(36)


def test_build_availability_files_round_trip(tmp_path):
    from src import build_availability
    games, players = games_and_players(star_out=(12,))
    table, forms = build_availability.build(games, players)
    table.to_csv(tmp_path / "missing.csv", index=False)
    back = build_availability.read_missing(tmp_path / "missing.csv")
    assert back.iloc[-1]["home_missing"] == ["P10"] and back.iloc[0]["home_missing"] == []
    assert set(forms) == {"results_through", "bench", "teams"} and set(forms["teams"]) == {"BOS", "NYK"}
    assert build_availability.read_missing(tmp_path / "none.csv") is None
