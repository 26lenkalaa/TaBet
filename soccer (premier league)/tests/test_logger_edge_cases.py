"""Logger edge cases: data that arrives late, out of order or inconsistent, and side steps that fail.

Added after 2026-12-04, when FPL marked a match finished before football-data had its result and seven runs
failed. The rule these tests pin down: a short-lived disagreement between sources never stops a run; a lasting
one still does (so a real data problem is not hidden); and no side step can stop the live records.
"""
import json

import pandas as pd
import pytest

import tabet.forecast as FC
import tabet.fpl as FPL
import tabet.prospective as PR

NOW = pd.Timestamp.now(tz="UTC").floor("min")


def _iso(t: pd.Timestamp) -> str:
    return t.strftime("%Y-%m-%dT%H:%M:%SZ")


# ---- the FPL loader: results file vs FPL ------------------------------------------------------------------

TEAMS = [(1, "Tottenham"), (2, "Fulham"), (3, "Chelsea"), (4, "Liverpool")]


def _write_live(d, fixtures):
    """A tiny live-season folder: 4 teams, one player per side, the given fixtures (all in gameweek 1)."""
    d.mkdir(parents=True, exist_ok=True)
    elements = [{"id": 10 + t, "code": 100 + t, "web_name": f"p{t}", "element_type": 3, "team": t} for t, _ in TEAMS]
    (d / "bootstrap.json").write_text(json.dumps({
        "teams": [{"id": t, "name": n} for t, n in TEAMS], "elements": elements,
        "events": [{"id": 1, "finished": True, "deadline_time": _iso(NOW - pd.Timedelta(days=9))}]}))
    rows, live = [], []
    for f in fixtures:
        rows.append({"id": f["id"], "event": f.get("event", 1), "team_h": f["h"], "team_a": f["a"],
                     "finished": f["finished"], "kickoff_time": f["kickoff"], "team_h_score": f.get("hs"),
                     "team_a_score": f.get("as"),
                     "stats": [{"identifier": "bps", "h": [{"element": 10 + f["h"]}], "a": [{"element": 10 + f["a"]}]}]})
        for t in (f["h"], f["a"]):
            st = {"minutes": 90, "starts": 1, "goals_scored": 0, "assists": 0, "expected_goals": "0.3",
                  "expected_assists": "0.1", "expected_goals_conceded": "1.0", "threat": "10", "creativity": "10",
                  "influence": "10", "bonus": 0, "bps": 10}
            live.append({"id": 10 + t, "stats": st, "explain": [{"fixture": f["id"]}]})
    (d / "fixtures.json").write_text(json.dumps(rows))
    (d / "gw01.json").write_text(json.dumps({"elements": live}))


def _matches(*played):
    """The results file: (match_id, home_id, away_id, kickoff, hg, ag)."""
    return pd.DataFrame([{"season": "2026-27", "match_id": m, "home_id": h, "away_id": a,
                          "kickoff_utc": pd.Timestamp(k), "home_goals": hg, "away_goals": ag}
                         for m, h, a, k, hg, ag in played],
                        columns=["season", "match_id", "home_id", "away_id", "kickoff_utc", "home_goals", "away_goals"])


@pytest.fixture
def live(tmp_path, monkeypatch):
    d = tmp_path / "2026-27-live"
    monkeypatch.setattr(FPL, "fetch_live_season", lambda season, raw_dir=None, refresh=True: d)
    return d


def test_dec_4_case_a_match_finished_on_fpl_but_not_yet_in_the_results_file(live, capsys):
    k1, k2 = NOW - pd.Timedelta(days=5), NOW - pd.Timedelta(hours=14)
    _write_live(live, [{"id": 1, "h": 3, "a": 4, "finished": True, "kickoff": _iso(k1), "hs": 1, "as": 1},
                       {"id": 2, "h": 1, "a": 2, "finished": True, "kickoff": _iso(k2), "hs": 2, "as": 0}])
    app = FPL.load_live_season("2026-27", _matches(("m1", "chelsea", "liverpool", k1, 1, 1)))
    assert set(app["match_id"]) == {"m1"}               # the late match is left out, not a crash
    assert "not yet in the results file" in capsys.readouterr().err


def test_a_match_missing_from_the_results_file_for_more_than_4_days_still_stops_the_run(live):
    k = NOW - pd.Timedelta(days=5)
    _write_live(live, [{"id": 2, "h": 1, "a": 2, "finished": True, "kickoff": _iso(k), "hs": 2, "as": 0}])
    with pytest.raises(FPL.FplError, match="not in match table"):
        FPL.load_live_season("2026-27", _matches())


def test_one_late_and_one_long_missing_match_still_stops_the_run(live):
    _write_live(live, [{"id": 1, "h": 3, "a": 4, "finished": True, "kickoff": _iso(NOW - pd.Timedelta(days=8))},
                       {"id": 2, "h": 1, "a": 2, "finished": True, "kickoff": _iso(NOW - pd.Timedelta(hours=3))}])
    with pytest.raises(FPL.FplError, match="1 finished"):
        FPL.load_live_season("2026-27", _matches())


def test_a_finished_match_with_no_kickoff_time_is_never_waved_through(live):
    _write_live(live, [{"id": 2, "h": 1, "a": 2, "finished": True, "kickoff": None}])
    with pytest.raises(FPL.FplError):
        FPL.load_live_season("2026-27", _matches())


def test_unfinished_and_provisional_matches_are_ignored(live):
    k = NOW - pd.Timedelta(hours=2)
    _write_live(live, [{"id": 2, "h": 1, "a": 2, "finished": False, "kickoff": _iso(k), "hs": 1, "as": 0},
                       {"id": 3, "h": 3, "a": 4, "finished": False, "kickoff": _iso(NOW + pd.Timedelta(days=2))}])
    assert FPL.load_live_season("2026-27", _matches()).empty


def test_a_just_corrected_score_warns_and_keeps_the_results_file(live, capsys):
    k = NOW - pd.Timedelta(hours=20)
    _write_live(live, [{"id": 2, "h": 1, "a": 2, "finished": True, "kickoff": _iso(k), "hs": 2, "as": 1}])
    app = FPL.load_live_season("2026-27", _matches(("m2", "tottenham", "fulham", k, 2, 0)))
    assert set(app["match_id"]) == {"m2"}
    assert "results file kept" in capsys.readouterr().err


def test_an_old_score_disagreement_still_stops_the_run(live):
    k = NOW - pd.Timedelta(days=10)
    _write_live(live, [{"id": 2, "h": 1, "a": 2, "finished": True, "kickoff": _iso(k), "hs": 2, "as": 1}])
    with pytest.raises(FPL.FplError, match="score disagrees"):
        FPL.load_live_season("2026-27", _matches(("m2", "tottenham", "fulham", k, 2, 0)))


def test_the_results_file_ahead_of_fpl_is_fine(live):
    k = NOW - pd.Timedelta(hours=3)
    _write_live(live, [{"id": 2, "h": 1, "a": 2, "finished": False, "kickoff": _iso(k)}])
    assert FPL.load_live_season("2026-27", _matches(("m2", "tottenham", "fulham", k, 2, 0))).empty


# ---- the fixture list -------------------------------------------------------------------------------------

def test_postponed_and_finished_fixtures_are_not_forecast(live, monkeypatch):
    monkeypatch.setattr(FC, "fetch_live_season", lambda season, refresh=True: live)
    soon = _iso(NOW + pd.Timedelta(days=1))
    _write_live(live, [{"id": 1, "h": 3, "a": 4, "finished": False, "kickoff": soon},
                       {"id": 2, "h": 1, "a": 2, "finished": False, "kickoff": None, "event": None},   # postponed
                       {"id": 3, "h": 2, "a": 1, "finished": False, "kickoff": soon, "event": None},   # kickoff, no gw
                       {"id": 4, "h": 4, "a": 3, "finished": True, "kickoff": _iso(NOW - pd.Timedelta(days=1))}])
    up = FC.upcoming_fixtures("2026-27")
    assert list(up["fpl_fixture"]) == [1] and up["home_id"].iloc[0] == "chelsea"


# ---- log_due: side steps never stop the live records ------------------------------------------------------

KO = NOW + pd.Timedelta(hours=25)


def _fake_fc(ids):
    fx = [{"fpl_fixture": i, "gameweek": 14, "kickoff_utc": KO.isoformat(), "home_id": "chelsea", "away_id": "liverpool",
           "p_home": 0.4, "p_draw": 0.3, "p_away": 0.3, "components": {}, "with_lineups": {}} for i in ids]
    return {"fixtures": fx, "lineup_sources": {"retrieved_utc": "x"}, "git_commit": "abc", "results_through": "x",
            "n_train_matches": 1, "xi_stage2": {}, "source_updated": {}, "lineup_unresolved": {}, "availability": []}


@pytest.fixture
def logger(tmp_path, monkeypatch):
    """log_due with every network step replaced; returns a dict of switches to make steps fail."""
    fail = {}

    def maybe(name, value=None):
        def f(*a, **k):
            if name in fail:
                raise fail[name]
            return value
        return f
    fx = pd.DataFrame({"fpl_fixture": [134, 135], "gameweek": 14, "kickoff_utc": [KO, KO + pd.Timedelta(days=3)],
                       "home_id": "chelsea", "away_id": "liverpool"})
    monkeypatch.setattr(PR, "LOG", tmp_path / "log.jsonl")
    monkeypatch.setattr(PR, "LOG_DIR", tmp_path)
    monkeypatch.setattr(PR, "upcoming_fixtures", lambda refresh=True: fx)
    monkeypatch.setattr(PR, "snapshot_live_xg", maybe("snapshot"))
    monkeypatch.setattr(PR, "daily_refresh", maybe("daily"))
    monkeypatch.setattr(PR, "refresh_results", maybe("results", True))
    monkeypatch.setattr(PR, "fetch_live_season", maybe("transfers"))

    def forecast(**k):
        if "forecast" in fail:
            raise fail["forecast"]
        return _fake_fc(k["fixture_ids"])
    monkeypatch.setattr(PR, "forecast", forecast)
    import tabet.kickoff as K
    import tabet.shadow as S
    import tabet.transfers as T
    monkeypatch.setattr(T, "auto_refresh", maybe("transfers"))
    monkeypatch.setattr(K, "log_kickoff", maybe("kickoff", []))
    monkeypatch.setattr(S, "write_shadow", maybe("shadow", 0))
    return fail


def _log(tmp_path):
    p = tmp_path / "log.jsonl"
    return [json.loads(x) for x in p.read_text().splitlines()] if p.exists() else []


@pytest.mark.parametrize("step", ["snapshot", "daily", "transfers", "kickoff", "shadow"])
def test_a_failing_side_step_never_stops_the_live_record(logger, tmp_path, step):
    logger[step] = RuntimeError(f"{step} is down")
    recs = PR.log_due(now=NOW)
    assert [r["fpl_fixture"] for r in recs] == [134]
    assert [(r["fpl_fixture"], r["record_role"]) for r in _log(tmp_path)] == [(134, "primary")]


def test_all_side_steps_failing_at_once_still_logs(logger, tmp_path):
    for s in ("snapshot", "daily", "transfers", "kickoff", "shadow"):
        logger[s] = OSError("network down")
    assert len(PR.log_due(now=NOW)) == 1 and len(_log(tmp_path)) == 1


def test_a_failed_forecast_fails_the_run_loudly_and_writes_nothing(logger, tmp_path):
    logger["forecast"] = FPL.FplError("2026-27: 1 finished FPL fixtures not in match table")
    with pytest.raises(FPL.FplError):
        PR.log_due(now=NOW)
    assert _log(tmp_path) == []                          # no half-written record; the alert step reports it


def test_a_rerun_in_the_same_window_writes_nothing_twice(logger, tmp_path):
    PR.log_due(now=NOW)
    assert PR.log_due(now=NOW + pd.Timedelta(minutes=30)) == []
    assert len(_log(tmp_path)) == 1 and PR.duplicate_keys(tmp_path / "log.jsonl") == []


def test_a_due_fixture_missing_from_the_forecast_output_is_skipped_not_crashed(logger, tmp_path, monkeypatch):
    monkeypatch.setattr(PR, "forecast", lambda **k: _fake_fc([]))
    assert PR.log_due(now=NOW) == [] and _log(tmp_path) == []


def test_the_failed_run_after_recovery_logs_normally(logger, tmp_path):
    logger["forecast"] = FPL.FplError("boom")
    with pytest.raises(FPL.FplError):
        PR.log_due(now=NOW)
    del logger["forecast"]
    assert len(PR.log_due(now=NOW + pd.Timedelta(minutes=30))) == 1


# ---- heartbeat: what the alert step needs to know ---------------------------------------------------------

def test_heartbeat_lists_fixtures_inside_their_24h_window_without_a_primary_record():
    fx = pd.DataFrame({"fpl_fixture": [134, 131], "gameweek": 14, "home_id": "h", "away_id": "a",
                       "kickoff_utc": pd.to_datetime(["2026-12-05 12:30", "2026-12-05 15:00"], utc=True)})
    now = pd.Timestamp("2026-12-04 11:00", tz="UTC")                 # 134's 24 h window is open; 131's is not yet
    fallback_only = {(134, 26.0, PR._ko(fx["kickoff_utc"][0])), (131, 26.0, PR._ko(fx["kickoff_utc"][1]))}
    hb = PR.heartbeat(now, fixtures=fx, logged=fallback_only)
    assert hb["primary_open_now"] == [134]
    assert hb["window_open_now"] is False                         # why the 3-hour rule alone missed Dec 4
    done = fallback_only | {(134, 24.0, PR._ko(fx["kickoff_utc"][0]))}
    assert PR.heartbeat(now, fixtures=fx, logged=done)["primary_open_now"] == []


def test_a_kickoff_moved_after_logging_is_reported_but_not_missed():
    """Dec 5: Man United v Coventry was logged for 15:00 and then kicked off at 16:35. Its window under the new
    kickoff had passed, so no new record was possible; that is a superseded record, not a logger miss."""
    old_ko, new_ko = pd.Timestamp("2026-12-05 15:00", tz="UTC"), pd.Timestamp("2026-12-05 16:35", tz="UTC")
    fx = pd.DataFrame({"fpl_fixture": [137, 131], "home_id": ["man_united", "aston_villa"],
                       "away_id": ["coventry", "crystal_palace"], "kickoff_utc": [new_ko, old_ko]})
    done = {(137, 24.0, PR._ko(old_ko))}                 # 131 has no record at all: a real miss
    hb = PR.heartbeat(pd.Timestamp("2026-12-06 19:30", tz="UTC"), fixtures=fx, logged=done)
    assert hb["missed"] == [131] and hb["moved_after_logging"] == [137]
