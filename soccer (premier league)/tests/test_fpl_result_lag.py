"""A finished FPL fixture that football-data hasn't published yet (tabet.fpl.RESULT_LAG)."""
import pandas as pd
import pytest

from tabet.fpl import FplError, _join_matches


def _fx(kickoff):
    return pd.DataFrame({"fixture": [1, 2], "home_id": ["a", "c"], "away_id": ["b", "d"], "finished": [True, True],
                         "team_h_score": [1, 0], "team_a_score": [0, 2], "kickoff_time": ["2026-11-01T15:00:00Z", kickoff]})


MATCHES = pd.DataFrame({"season": ["2026-27"], "match_id": ["m1"], "home_id": ["a"], "away_id": ["b"],
                        "kickoff_utc": [pd.Timestamp("2026-11-01T15:00Z")], "home_goals": [1], "away_goals": [0]})


def test_recent_finished_fixture_without_result_is_skipped(capsys):
    recent = (pd.Timestamp.now(tz="UTC") - pd.Timedelta(hours=14)).strftime("%Y-%m-%dT%H:%M:%SZ")
    j = _join_matches(_fx(recent), MATCHES, "2026-27")
    assert list(j["fixture"]) == [1]
    assert "not yet in the results file" in capsys.readouterr().err


def test_old_finished_fixture_without_result_still_fails():
    old = (pd.Timestamp.now(tz="UTC") - pd.Timedelta(days=6)).strftime("%Y-%m-%dT%H:%M:%SZ")
    with pytest.raises(FplError):
        _join_matches(_fx(old), MATCHES, "2026-27")


def test_archive_without_kickoff_time_still_fails():
    with pytest.raises(FplError):
        _join_matches(_fx("x").drop(columns="kickoff_time"), MATCHES, "2026-27")
