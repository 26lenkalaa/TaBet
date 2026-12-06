"""Tests for over_under.py: picks, grading and the private ledger (no network)."""

import sys
from pathlib import Path

import pandas as pd
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))   # the basketball/ folder

from src import over_under  # noqa: E402


def test_pick_follows_the_model_total_against_the_line():
    assert over_under.pick(230.4, 225.5) == "over"
    assert over_under.pick(219.0, 225.5) == "under"
    assert over_under.pick(225.5, 225.5) is None
    assert over_under.pick(230.0, None) is None
    assert over_under.pick(230.0, float("nan")) is None


@pytest.mark.parametrize("choice, line, actual, expected", [
    ("over", 220.5, 230, True), ("over", 220.5, 210, False),
    ("under", 220.5, 210, True), ("under", 220.5, 230, False),
    ("over", 220.0, 220, None),       # push
    (None, 220.5, 230, None),
])
def test_hit(choice, line, actual, expected):
    assert over_under.hit(choice, line, actual) == expected


def live(rows):
    return pd.DataFrame(rows, columns=["date", "home", "away", "total", "retrieved_utc"])


def test_lines_by_game_skips_games_without_a_total():
    lines = over_under.lines_by_game(live([("2026-12-03", "MIA", "WAS", 231.5, "2026-12-03T15:41:00Z"),
                                           ("2026-12-03", "CHI", "CLE", None, "2026-12-03T15:41:00Z")]))
    assert lines == {("2026-12-03", "MIA", "WAS"): (231.5, "2026-12-03T15:41:00Z")}
    assert over_under.lines_by_game(None) == {}


def upcoming(pick):
    return [{"game_id": "0022600337", "game_date": "2026-12-03", "home_team": "MIA", "away_team": "WAS", "ou": pick}]


def test_ledger_keeps_the_newest_line_for_each_game():
    first = over_under.update_ledger(over_under.empty_ledger(), upcoming("over"),
                                     {("2026-12-03", "MIA", "WAS"): (231.5, "2026-12-03T15:41:00Z")})
    later = over_under.update_ledger(first, upcoming("under"),
                                     {("2026-12-03", "MIA", "WAS"): (240.5, "2026-12-03T22:41:00Z")})
    assert later[["total", "pick"]].values.tolist() == [[240.5, "under"]]
    older = over_under.update_ledger(later, upcoming("over"),
                                     {("2026-12-03", "MIA", "WAS"): (231.5, "2026-12-03T15:41:00Z")})
    assert older[["total", "pick"]].values.tolist() == [[240.5, "under"]]


def test_games_without_a_pick_or_line_are_not_saved():
    assert over_under.update_ledger(over_under.empty_ledger(), upcoming(None),
                                    {("2026-12-03", "MIA", "WAS"): (231.5, "x")}).empty
    assert over_under.update_ledger(over_under.empty_ledger(), upcoming("over"), {}).empty


def test_ledger_round_trips_through_a_file(tmp_path):
    ledger = over_under.update_ledger(over_under.empty_ledger(), upcoming("over"),
                                      {("2026-12-03", "MIA", "WAS"): (231.5, "2026-12-03T15:41:00Z")})
    file = tmp_path / "ou_picks.csv"
    ledger.to_csv(file, index=False)
    back = over_under.read_ledger(file)
    assert back["game_id"].tolist() == ["0022600337"] and back["total"].tolist() == [231.5]
    assert over_under.read_ledger(tmp_path / "missing.csv").empty


def test_a_missing_ledger_in_the_bucket_starts_empty(monkeypatch):
    def not_found(bucket, path):
        raise OSError("Supabase storage GET /storage/v1/object/basketball-odds/ou_picks.csv: HTTP 400 b'not_found'")
    monkeypatch.setattr(over_under.storage, "get", not_found)
    assert over_under.download_ledger().empty


def test_other_bucket_errors_are_not_hidden(monkeypatch):
    def down(bucket, path):
        raise OSError("Could not reach Supabase: timed out")
    monkeypatch.setattr(over_under.storage, "get", down)
    with pytest.raises(OSError, match="timed out"):
        over_under.download_ledger()
