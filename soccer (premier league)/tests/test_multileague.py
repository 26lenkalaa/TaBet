"""Amendment A16: the multi-league S2 shadow logger (tabet/multileague.py), on synthetic divisions."""
import json

import numpy as np
import pandas as pd
import pytest

import tabet.multileague as M

NOW = pd.Timestamp("2026-12-04 12:00", tz="UTC")
TEAMS = {"XX": [f"Team{i}" for i in range(8)], "YY": [f"Club{i}" for i in range(8)]}


def _csv(rows, xg=True, odds=False) -> bytes:
    cols = ["Div", "Date", "Time", "HomeTeam", "AwayTeam", "FTHG", "FTAG", "FTR"] + (["HxG", "AxG"] if xg else []) \
        + (["PSH", "PSD", "PSA"] if odds else [])
    out = [",".join(cols)]
    for r in rows:
        out.append(",".join(str(r.get(c, "")) for c in cols))
    return ("\n".join(out) + "\n").encode()


def _season(div, start, n_rounds, rng, played_before=None, xg=True):
    """Double round-robin-ish rounds, one round a week from `start`; results only before `played_before`."""
    teams = TEAMS[div]
    rows = []
    for k in range(n_rounds):
        day = pd.Timestamp(start) + pd.Timedelta(days=7 * k)
        order = list(rng.permutation(teams))
        for i in range(0, len(order), 2):
            h, a = order[i], order[i + 1]
            r = {"Div": div, "Date": day.strftime("%d/%m/%Y"), "Time": "15:00", "HomeTeam": h, "AwayTeam": a}
            ko = day.tz_localize("Europe/London") + pd.Timedelta(hours=15)
            if played_before is None or ko < played_before:
                hg, ag = rng.poisson(1.5), rng.poisson(1.1)
                r.update(FTHG=hg, FTAG=ag, FTR="H" if hg > ag else "A" if ag > hg else "D")
                if xg:
                    r.update(HxG=round(rng.gamma(3, 0.5), 2), AxG=round(rng.gamma(3, 0.4), 2))
            rows.append(r)
    return rows


@pytest.fixture
def world(tmp_path, monkeypatch):
    rng = np.random.default_rng(0)
    hist = {d: pd.concat([M._season_frame(_csv(_season(d, f"{y}-08-10", 14, rng, xg=False)), d).assign(
        season=f"{y}-{(y + 1) % 100:02d}") for y in (2024, 2025)], ignore_index=True) for d in TEAMS}
    cur = {d: _csv(_season(d, "2026-08-08", 20, rng, played_before=NOW)) for d in TEAMS}
    calls = []

    def fetch(div, code):
        calls.append(div)
        return cur[div]
    monkeypatch.setattr(M, "DIVS", tuple(TEAMS))
    monkeypatch.setattr(M, "LEDGER_TEST_DIVS", tuple(TEAMS))
    monkeypatch.setattr(M, "_claim", lambda: None)
    monkeypatch.setattr(M, "DATA", tmp_path / "data")
    fx = pd.concat([M._season_frame(_csv([r for r in _season(d, "2026-08-08", 20, np.random.default_rng(0))][:0]), d)
                    for d in TEAMS])           # empty, only for the columns
    return {"tmp": tmp_path, "hist": hist, "cur": cur, "fetch": fetch, "calls": calls, "fx_cols": fx.columns}


def _fixtures(world, hours_ahead, div="XX", home="Team0", away="Team1"):
    ko = NOW + pd.Timedelta(hours=hours_ahead)
    return pd.DataFrame({"division": [div], "home_id": [f"{div.lower()}_{home.lower()}"],
                         "away_id": [f"{div.lower()}_{away.lower()}"], "home_team": [home], "away_team": [away],
                         "kickoff_utc": [ko]})


def _run(world, fx, now=NOW, **kw):
    t = world["tmp"]
    return M.run(now, fx, fetch=world["fetch"], path=t / "ml.jsonl", wf_path=t / "wf.json", params=t / "p.json",
                 load_history=lambda d: world["hist"][d], **kw)


def test_one_record_per_fixture_with_four_valid_candidates(world):
    out = _run(world, _fixtures(world, 30))
    assert len(out) == 1 and out[0]["eligible"]
    for p in out[0]["candidates"].values():
        assert abs(sum(p.values()) - 1) < 1e-9 and min(p.values()) > 0
    assert set(out[0]["candidates"]) == {"m0", "m0S2", "D0", "S2"}
    assert out[0]["stage2"]["m0"]["n_rows"] == out[0]["stage2"]["m0S2"]["n_rows"] > 0   # pooled over both divisions
    assert _run(world, _fixtures(world, 30), now=NOW + pd.Timedelta(minutes=30)) == []   # same kickoff: never twice


def test_only_fixtures_2_to_48_hours_ahead(world):
    assert _run(world, _fixtures(world, 1.5)) == []
    assert _run(world, _fixtures(world, 49)) == []
    assert len(_run(world, _fixtures(world, 47))) == 1


def test_a_team_without_enough_history_is_logged_as_excluded(world):
    out = _run(world, _fixtures(world, 30, away="Newcomer"))
    assert out[0]["eligible"] is False and any("xx_newcomer" in w for w in out[0]["excluded"])
    assert "candidates" not in out[0]


def test_no_odds_are_read_or_kept_from_fixtures_csv(world):
    rows = [{"Div": "XX", "Date": "05/12/2026", "Time": "15:00", "HomeTeam": "Team0", "AwayTeam": "Team1",
             "PSH": 2.1, "PSD": 3.3, "PSA": 3.6}, {"Div": "E0", "Date": "05/12/2026", "Time": "12:30",
                                                   "HomeTeam": "Chelsea", "AwayTeam": "Liverpool", "PSH": 2.5}]
    fx = M.fixtures(NOW, fetch=lambda: _csv(rows, xg=False, odds=True))
    assert list(fx["division"]) == ["XX"] and not any(c.startswith("PS") for c in fx.columns)
    kept = (M.DATA / "fixtures_identity.csv").read_text()
    assert "PSH" not in kept and "3.6" not in kept


def test_division_files_are_downloaded_at_most_every_6_hours(world):
    _run(world, _fixtures(world, 30))
    n = len(world["calls"])
    _run(world, _fixtures(world, 30, home="Team2", away="Team3"), now=NOW + pd.Timedelta(hours=1))
    assert len(world["calls"]) == n                            # served from the local copy
    _run(world, _fixtures(world, 30, home="Team4", away="Team5"), now=NOW + pd.Timedelta(hours=7))
    assert len(world["calls"]) > n


def test_walk_forward_rates_use_only_earlier_matches(world):
    """A match's cached D0 rates and xG features are the same whether or not later results exist."""
    cache_a, cache_b = {}, {}
    cur = M._season_frame(world["cur"]["XX"], "XX")
    done = pd.concat([world["hist"]["XX"], cur])
    done = done[done["status"] == "completed"].sort_values("kickoff_utc")
    first_half = done[done["kickoff_utc"] < pd.Timestamp("2026-10-01", tz="UTC")]
    M.walk_forward("XX", first_half, M._sides(cur[cur["kickoff_utc"] < pd.Timestamp("2026-10-01", tz="UTC")]), cache_a)
    M.walk_forward("XX", done, M._sides(cur), cache_b)
    for k, v in cache_a.items():
        assert np.allclose(v["d0"], cache_b[k]["d0"])
        assert (v["xg"] is None and cache_b[k]["xg"] is None) or np.allclose(v["xg"]["home"], cache_b[k]["xg"]["home"])


def test_s2_parameters_are_fitted_once_and_kept(world):
    _run(world, _fixtures(world, 30))
    p1 = json.loads((world["tmp"] / "p.json").read_text())
    _run(world, _fixtures(world, 30, home="Team2", away="Team3"), now=NOW + pd.Timedelta(days=1))
    assert json.loads((world["tmp"] / "p.json").read_text())["XX"] == p1["XX"]


def test_a_failure_writes_one_error_line_and_never_raises(world, monkeypatch):
    t = world["tmp"]

    def broken(*a, **k):
        raise ConnectionError("football-data is down")
    monkeypatch.setattr(M, "fixtures", broken)
    for _ in range(3):
        assert M.log_multileague(NOW, path=t / "ml.jsonl") == []
    lines = [json.loads(x) for x in (t / "ml.jsonl").read_text().splitlines()]
    assert len(lines) == 1 and "football-data is down" in lines[0]["error"]


def test_a_failed_download_falls_back_to_the_last_copy(world):
    _run(world, _fixtures(world, 30))

    def down(div, code):
        raise ConnectionError("503")
    out = M.run(NOW + pd.Timedelta(hours=7), _fixtures(world, 30, home="Team2", away="Team3"), fetch=down,
                path=world["tmp"] / "ml.jsonl", wf_path=world["tmp"] / "wf.json", params=world["tmp"] / "p.json",
                load_history=lambda d: world["hist"][d])
    assert len(out) == 1


def test_the_live_logs_are_never_touched(world):
    _run(world, _fixtures(world, 30))
    assert sorted(p.name for p in world["tmp"].iterdir() if p.is_file()) == ["ml.jsonl", "p.json", "wf.json"]


def test_the_real_ledger_allows_a16s_claims():
    M._claim()                               # raises LedgerError if a claimed cell is not registered or is taken
