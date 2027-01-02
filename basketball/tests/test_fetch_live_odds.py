"""Offline tests for fetch_live_odds.py, using a made-up response in The Odds API's layout."""

import json
import sys
from pathlib import Path

import pandas as pd
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))   # the basketball/ folder

import src.ingest.fetch_live_odds as flo  # noqa: E402

RETRIEVED = pd.Timestamp("2026-11-30T15:00:00Z")


def book(key, home_ml, away_ml, home_spread, total, home="Boston Celtics", away="New York Knicks",
         last_update="2026-11-30T14:55:00Z"):
    return {"key": key, "title": key, "last_update": last_update, "markets": [
        {"key": "h2h", "outcomes": [{"name": home, "price": home_ml}, {"name": away, "price": away_ml}]},
        {"key": "spreads", "outcomes": [{"name": home, "price": -110, "point": home_spread},
                                        {"name": away, "price": -110, "point": -home_spread}]},
        {"key": "totals", "outcomes": [{"name": "Over", "price": -110, "point": total},
                                       {"name": "Under", "price": -110, "point": total}]},
    ]}


def event(event_id, commence, home="Boston Celtics", away="New York Knicks", bookmakers=None):
    return {"id": event_id, "sport_key": "basketball_nba", "commence_time": commence,
            "home_team": home, "away_team": away, "bookmakers": bookmakers or []}


@pytest.fixture
def body():
    return json.dumps([
        # 7:30pm Eastern on Nov 30 is 00:30 UTC on Dec 1: the row's date must be Nov 30.
        event("e1", "2026-12-01T00:30:00Z", bookmakers=[
            book("draftkings", -200, 170, -5.5, 220.5),
            book("fanduel", -190, 160, -5.0, 221.5, last_update="2026-11-30T14:58:00Z"),
            book("betmgm", -210, 175, -6.0, 221.0),
        ]),
        event("e2", "2026-12-01T03:00:00Z", home="LA Clippers", away="Golden State Warriors", bookmakers=[
            book("draftkings", 105, -125, 1.5, 230.0, home="LA Clippers", away="Golden State Warriors"),
        ]),
        event("e0", "2026-11-30T13:00:00Z", home="Miami Heat", away="Orlando Magic"),   # already started
    ]).encode()


def test_parse_takes_the_median_line_per_game(body):
    odds = flo.parse(body, RETRIEVED)
    assert list(odds["event_id"]) == ["e1", "e2"]
    celtics = odds.iloc[0]
    assert (celtics["home"], celtics["away"]) == ("BOS", "NYK")
    assert celtics["spread"] == -5.5
    assert celtics["total"] == 221.0
    assert celtics["home_ml"] == -200.0 and celtics["away_ml"] == 170.0
    assert celtics["n_books"] == 3
    assert celtics["last_update_utc"] == "2026-11-30T14:58:00Z"
    assert 0.62 < celtics["market_home_win_prob"] < 0.66
    assert celtics["retrieved_utc"] == "2026-11-30T15:00:00Z"


def test_dates_are_eastern_like_nba_com(body):
    odds = flo.parse(body, RETRIEVED)
    assert list(odds["date"]) == ["2026-11-30", "2026-11-30"]
    assert odds.iloc[0]["commence_utc"] == "2026-12-01T00:30:00Z"


def test_started_games_are_dropped_unless_asked(body):
    assert "e0" not in set(flo.parse(body, RETRIEVED)["event_id"])
    assert "e0" in set(flo.parse(body, RETRIEVED, include_started=True)["event_id"])


def test_game_without_bookmakers_has_empty_lines(body):
    started = flo.parse(body, RETRIEVED, include_started=True).set_index("event_id").loc["e0"]
    assert started["n_books"] == 0
    assert pd.isna(started["spread"]) and pd.isna(started["home_ml"]) and pd.isna(started["market_home_win_prob"])


def test_median_moneyline_works_across_even_money():
    # -110 and +110 are on either side of even money; the median of the raw numbers (0) is not a price.
    assert abs(flo.median_moneyline([-110.0, 110.0])) == 100.0
    assert flo.median_moneyline([]) is None


def test_empty_response_gives_empty_table():
    odds = flo.parse(b"[]", RETRIEVED)
    assert odds.empty
    assert list(flo.attach_game_ids(odds, None).columns) == flo.COLUMNS


def test_error_object_is_rejected():
    with pytest.raises(ValueError, match="Unexpected response"):
        flo.parse(json.dumps({"message": "Usage quota has been reached"}).encode(), RETRIEVED)


def test_unknown_team_is_an_error():
    body = json.dumps([event("x", "2026-12-01T00:30:00Z", home="Seattle Storm")]).encode()
    with pytest.raises(ValueError, match="Unknown team"):
        flo.parse(body, RETRIEVED)


def test_fetch_attaches_nba_game_ids(body):
    schedule = pd.DataFrame({"game_id": ["0022600301"], "date": ["2026-11-30"], "home": ["BOS"], "away": ["NYK"]})
    headers = {"x-requests-remaining": "497", "x-requests-used": "3", "x-requests-last": "3"}
    odds, got = flo.fetch("key", RETRIEVED, download=lambda key: (body, headers), schedule=schedule)
    assert got["x-requests-remaining"] == "497"
    assert list(odds.columns) == flo.COLUMNS
    assert odds.iloc[0]["game_id"] == "0022600301"
    assert pd.isna(odds.iloc[1]["game_id"])


def test_main_without_key_fails(monkeypatch, tmp_path, capsys):
    monkeypatch.setattr(flo, "api_key", lambda: None)
    assert flo.main(["--output", str(tmp_path / "o.csv")]) == 1
    assert "ODDS_API_KEY" in capsys.readouterr().err


def test_main_writes_latest_and_appends_history(monkeypatch, tmp_path, body):
    monkeypatch.setattr(flo, "api_key", lambda: "key")
    monkeypatch.setattr(flo, "download", lambda key: (body, {name: "" for name in flo.CREDIT_HEADERS}))
    monkeypatch.setattr(flo, "now", lambda: RETRIEVED)
    output, history = tmp_path / "latest.csv", tmp_path / "history.csv"
    args = ["--output", str(output), "--history", str(history), "--schedule", str(tmp_path / "none.csv")]
    assert flo.main(args) == 0
    assert flo.main(args) == 0
    assert len(pd.read_csv(output)) == 2
    assert len(pd.read_csv(history)) == 4


@pytest.fixture
def bucket(monkeypatch):
    """A fake private bucket: path -> bytes."""
    files = {}
    monkeypatch.setattr(flo.storage, "configured", lambda: True)
    monkeypatch.setattr(flo.storage, "ensure_bucket", lambda name: None)
    monkeypatch.setattr(flo.storage, "put", lambda name, path, data: files.__setitem__(path, data) or f"{name}/{path}")
    monkeypatch.setattr(flo.storage, "get", lambda name, path: files[path])
    return files


def test_upload_saves_latest_and_a_snapshot(monkeypatch, tmp_path, body, bucket):
    monkeypatch.setattr(flo, "api_key", lambda: "key")
    monkeypatch.setattr(flo, "download", lambda key: (body, {}))
    monkeypatch.setattr(flo, "now", lambda: RETRIEVED)
    args = ["--output", str(tmp_path / "o.csv"), "--history", str(tmp_path / "h.csv"),
            "--schedule", str(tmp_path / "none.csv"), "--upload"]
    assert flo.main(args) == 0
    assert set(bucket) == {"latest.csv", "snapshots/2026-11-30T1500Z.csv"}
    assert bucket["latest.csv"] == (tmp_path / "o.csv").read_bytes()


def test_from_bucket_copies_latest_without_calling_the_api(monkeypatch, tmp_path, body, bucket):
    bucket["latest.csv"] = flo.attach_game_ids(flo.parse(body, RETRIEVED), None).to_csv(index=False).encode()
    monkeypatch.setattr(flo, "download", lambda key: pytest.fail("the API must not be called"))
    output = tmp_path / "o.csv"
    assert flo.main(["--output", str(output), "--from-bucket"]) == 0
    assert list(flo.read_latest(output)["event_id"]) == ["e1", "e2"]


def test_bucket_options_need_supabase(monkeypatch, tmp_path, capsys):
    monkeypatch.setattr(flo.storage, "configured", lambda: False)
    assert flo.main(["--output", str(tmp_path / "o.csv"), "--from-bucket"]) == 1
    assert "SUPABASE_URL" in capsys.readouterr().err
