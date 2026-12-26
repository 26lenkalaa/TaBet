"""Amendment A16 (docs/PROSPECTIVE_PROTOCOL.md): S2 under the xG stage in eleven other divisions.

Called once per logger run, after the live, shadow, kickoff and odds steps, inside its own handler and time
limit. Each fixture in football-data's fixtures.csv (fetched at most hourly; only the Div/Date/Time/team columns are
read or kept) for one of DIVS with kickoff
2-48 h ahead gets one record in results/prospective/multileague.jsonl, from the first run that finds it:

    m0    D0 (live Dixon-Coles settings, refitted on the division's earlier matches) x the pooled xG stage
    m0S2  S2 (tabet/dynamic.py, A10 settings; static parameters fitted once per division) x the pooled xG stage
    D0, S2  the base models alone

The xG stage: opponent-adjusted xG strength (tabet.xg_strength, half-life 90 days, the division's 2026-27
team xG) -> Poisson on [att, -def of the opponent], standardised, L2 = 1, pooled over the eleven divisions and
refitted at every run on all completed 2026-27 matches; each training row's offset is the base model's
walk-forward rate for that match. No odds are read, and
log.jsonl, shadow.jsonl and kickoff.jsonl are never touched. Failures write an error line and return.
"""
from __future__ import annotations

import io
import json
import os
import signal
import subprocess
import tempfile
import time
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parent.parent
LOG_DIR = ROOT / "results" / "prospective"
LOG = LOG_DIR / "multileague.jsonl"
PARAMS = LOG_DIR / "multileague_s2_params.json"
DATA = ROOT / "data" / "processed" / "multileague"        # division files, history, walk-forward cache (not in git)
WF_CACHE = DATA / "walkforward.json"                      # walk-forward base rates and xG features, per match
FIXTURES_URL = "https://football-data.co.uk/fixtures.csv"

FAMILY = "S2ML"
DIVS = ("E1", "E2", "E3", "SC0", "D1", "I1", "SP1", "F1", "N1", "B1", "P1")
# 2026-27 cells already marked used in docs/data_ledger.csv (family B's pooling study trained on their early
# 2026-27 matches): logged, but only claimed as test data if the amendment says so (see LEDGER_TEST_DIVS)
LEDGER_OVERLAP = ("D1", "I1", "SP1", "F1")
LEDGER_TEST_DIVS = tuple(d for d in DIVS if d not in LEDGER_OVERLAP)
SEASON, CODE = "2026-27", "2627"
HIST_CODES = tuple(f"{y % 100:02d}{(y + 1) % 100:02d}" for y in range(2015, 2026))   # 2015-16 .. 2025-26
MIN_AHEAD, MAX_AHEAD = pd.Timedelta(hours=2), pd.Timedelta(hours=48)
REFRESH = pd.Timedelta(hours=6)
MIN_MATCHES, MIN_XG = 5, 3
HALF_LIFE, L2 = 90.0, 1.0
TIME_LIMIT_S = 300
FIXTURE_COLS = ("Div", "Date", "Time", "HomeTeam", "AwayTeam")    # everything else in fixtures.csv is odds


# ------------------------------------------------------------------------------------------- data

def _write(path: Path, text: str) -> None:
    """Atomic write: a time-out mid-write must never leave a broken cache behind."""
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + ".tmp")
    tmp.write_text(text)
    os.replace(tmp, path)


def _season_frame(raw: bytes, div: str) -> pd.DataFrame:
    """Parse a football-data CSV (bytes) for one division in the match schema (tabet.leagues)."""
    from .leagues import load_league_season
    with tempfile.TemporaryDirectory() as d:
        p = Path(d) / f"{div}_{CODE}.csv"
        p.write_bytes(raw)
        return load_league_season(p)


def current(div: str, now: pd.Timestamp, fetch=None) -> pd.DataFrame:
    """The division's 2026-27 file, downloaded at most once every 6 hours."""
    from .fd_cache import _download, clean
    DATA.mkdir(parents=True, exist_ok=True)
    path = DATA / f"{div}_{CODE}.csv"
    age = now - pd.Timestamp(path.stat().st_mtime, unit="s", tz="UTC") if path.exists() else None
    if age is None or age >= REFRESH:
        try:
            path.write_bytes(clean((fetch or _download)(div, CODE)))
            os.utime(path, (now.timestamp(), now.timestamp()))     # the copy's age is measured from the run time
        except Exception as e:  # noqa: BLE001 - an old copy is better than none; no copy re-raises
            if not path.exists():
                raise
            print(f"multileague: {div} refresh failed, using the copy from {age} ago ({str(e)[:80]})")
    return _season_frame(path.read_bytes(), div)


def history(div: str) -> pd.DataFrame:
    """2015-16 .. 2025-26 from the private football-data cache, kept on disk after the first load."""
    path = DATA / f"hist_{div}.pkl"
    if path.exists():
        return pd.read_pickle(path)
    from .fd_cache import seasons
    h = seasons([div], HIST_CODES)
    DATA.mkdir(parents=True, exist_ok=True)
    h.to_pickle(path)
    return h


def _download_fixtures() -> bytes:
    import urllib.request

    from .fpl import _ssl_context
    req = urllib.request.Request(FIXTURES_URL, headers={"User-Agent": "tabet-research/0.1"})
    with urllib.request.urlopen(req, timeout=60, context=_ssl_context()) as r:
        return r.read()


def fixture_list(raw: bytes) -> pd.DataFrame:
    """Upcoming fixtures for DIVS from a fixtures.csv body. Only the identity columns are parsed or kept."""
    t = pd.read_csv(io.BytesIO(raw), dtype=str, keep_default_na=False, encoding="utf-8-sig",
                    usecols=lambda c: c.strip() in FIXTURE_COLS)
    t.columns = [c.strip() for c in t.columns]
    parts = []
    for div, g in t[t["Div"].str.strip().isin(DIVS)].groupby(t["Div"].str.strip()):
        buf = io.StringIO()
        g.to_csv(buf, index=False)
        f = _season_frame(buf.getvalue().encode(), div)
        parts.append(f.assign(division=div)[["division", "home_id", "away_id", "home_team", "away_team", "kickoff_utc"]])
    return pd.concat(parts, ignore_index=True) if parts else pd.DataFrame(
        columns=["division", "home_id", "away_id", "home_team", "away_team", "kickoff_utc"])


def fixtures(now: pd.Timestamp, fetch=None) -> pd.DataFrame:
    """football-data's fixtures.csv, fetched at most hourly; only its fixture columns are kept on disk."""
    path = DATA / "fixtures_identity.csv"
    age = now - pd.Timestamp(path.stat().st_mtime, unit="s", tz="UTC") if path.exists() else None
    if age is None or age >= pd.Timedelta(hours=1):
        raw = (fetch or _download_fixtures)()
        t = pd.read_csv(io.BytesIO(raw), dtype=str, keep_default_na=False, encoding="utf-8-sig",
                        usecols=lambda c: c.strip() in FIXTURE_COLS)
        DATA.mkdir(parents=True, exist_ok=True)
        t.to_csv(path, index=False)
        os.utime(path, (now.timestamp(), now.timestamp()))
    return fixture_list(path.read_bytes())


# ------------------------------------------------------------------------------------------- models

def _sides(cur: pd.DataFrame) -> pd.DataFrame:
    """Team-match xG rows (tabet.xg_strength's input) from a division's completed 2026-27 matches."""
    m = cur[(cur["status"] == "completed") & cur["home_xg"].notna() & cur["away_xg"].notna()]
    h = pd.DataFrame({"match_id": m["match_id"], "kickoff_utc": m["kickoff_utc"], "team_id": m["home_id"],
                      "opponent_id": m["away_id"], "venue": "H", "xg": m["home_xg"]})
    a = pd.DataFrame({"match_id": m["match_id"], "kickoff_utc": m["kickoff_utc"], "team_id": m["away_id"],
                      "opponent_id": m["home_id"], "venue": "A", "xg": m["away_xg"]})
    return pd.concat([h, a], ignore_index=True)


def xg_features(sides: pd.DataFrame, cutoff: pd.Timestamp, home: str, away: str) -> dict | None:
    """[att, -def of the opponent] for each side from xG strength fitted on matches before the cutoff."""
    from .xg_strength import fit_xg_strength
    s = sides[sides["kickoff_utc"] < cutoff]
    if s.empty:
        return None
    r, _, _ = fit_xg_strength(s, cutoff, HALF_LIFE)
    if home not in r.index or away not in r.index:
        return None
    return {"home": [float(r.at[home, "att"]), float(-r.at[away, "def"])],
            "away": [float(r.at[away, "att"]), float(-r.at[home, "def"])]}


def _dc(done: pd.DataFrame, cutoff: pd.Timestamp):
    from .model import DixonColes, Hyperparams, promoted_team_seasons
    train = done[done["kickoff_utc"] < cutoff]
    return DixonColes(Hyperparams()).fit(train, cutoff, promoted_team_seasons(train))


def s2_params(div: str, done: pd.DataFrame, cutoff: pd.Timestamp, cache: Path = PARAMS) -> np.ndarray:
    """S2's static parameters for a division: fitted once, at its first A16 record, on all earlier matches."""
    from . import dynamic as D
    saved = json.loads(cache.read_text()) if cache.exists() else {}
    if div not in saved:
        before = done[done["kickoff_utc"] < cutoff]
        p, _ = D.prepare(before)
        th = D.fit(p, len(p.days))
        saved[div] = {"theta": [float(x) for x in th], "names": list(D.NAMES), "fitted_on": int(len(before)),
                      "fitted_at": cutoff.isoformat()}
        _write(cache, json.dumps(saved, indent=2) + "\n")
    return np.array(saved[div]["theta"])


def s2_rates(done: pd.DataFrame, theta: np.ndarray) -> pd.DataFrame:
    """Walk-forward (one-step-ahead) S2 rates for every completed match."""
    from . import dynamic as D
    p, m = D.prepare(done)
    lam, _, _ = D.filter_run(theta, p)
    return pd.DataFrame({"lam_home": lam[:, 0], "lam_away": lam[:, 1]}, index=m["match_id"].to_numpy())


def walk_forward(div: str, done: pd.DataFrame, sides: pd.DataFrame, cache: dict) -> None:
    """Fill cache[match_id] = {d0: [h, a], xg: {...}} for the division's completed 2026-27 matches not yet in it.
    D0 and the xG strength are fitted at each matchday's first kickoff on earlier matches only."""
    cur = done[(done["season"] == SEASON) & ~done["match_id"].isin(cache)]
    for _, day in cur.groupby(cur["kickoff_utc"].dt.tz_convert("Europe/London").dt.date):
        cutoff = day["kickoff_utc"].min()
        dc = _dc(done, cutoff)
        for m in day.itertuples():
            cache[m.match_id] = {"div": div, "d0": list(dc.expected_goals(m.home_id, m.away_id, SEASON)),
                                 "xg": xg_features(sides, cutoff, m.home_id, m.away_id)}


def stage2_rows(done_by_div: dict, s2_by_div: dict, cache: dict, cutoff: pd.Timestamp) -> pd.DataFrame:
    """Pooled training rows (one per team-match) for the xG stage: features, goals, both offsets."""
    rows = []
    for div, done in done_by_div.items():
        cur = done[(done["season"] == SEASON) & (done["kickoff_utc"] < cutoff)]
        s2 = s2_by_div.get(div)
        for m in cur.itertuples():
            c = cache.get(m.match_id)
            if not c or not c["xg"] or s2 is None or m.match_id not in s2.index:
                continue
            for i, side, goals in ((0, "home", m.home_goals), (1, "away", m.away_goals)):
                rows.append({"div": div, "f_att": c["xg"][side][0], "f_def_opp": c["xg"][side][1], "goals": float(goals),
                             "log_d0": np.log(c["d0"][i]), "log_s2": np.log(s2.at[m.match_id, "lam_" + side])})
    return pd.DataFrame(rows)


def fit_stage(rows: pd.DataFrame, base: str) -> dict:
    from .shadow import stage2
    st = stage2(rows, rows[base].to_numpy(), ["f_att", "f_def_opp"], L2, fill=False)
    return {**st, "cols": ["f_att", "f_def_opp"], "l2": L2, "n_rows": int(len(rows))}


def _hda(lh: float, la: float, rho: float) -> dict:
    from .shadow import _hda as h
    return h(lh, la, rho)


def next_s2(done: pd.DataFrame, theta: np.ndarray, home: str, away: str, kickoff: pd.Timestamp) -> tuple[float, float]:
    from .shadow import next_rates
    return next_rates(done, theta, home, away, kickoff, SEASON)


# ------------------------------------------------------------------------------------------- logging

def _key(r: dict) -> tuple:
    return (r["division"], r["home_id"], r["away_id"], pd.Timestamp(r["kickoff_utc"]).isoformat())


def logged(path: Path = LOG) -> set:
    if not path.exists():
        return set()
    return {_key(r) for r in map(json.loads, filter(str.strip, path.read_text().splitlines())) if "division" in r}


def eligibility(done: pd.DataFrame, sides: pd.DataFrame, home: str, away: str, cutoff: pd.Timestamp) -> list[str]:
    why = []
    before = done[done["kickoff_utc"] < cutoff]
    s = sides[sides["kickoff_utc"] < cutoff]
    for t in (home, away):
        if int(((before["home_id"] == t) | (before["away_id"] == t)).sum()) < MIN_MATCHES:
            why.append(f"{t}: fewer than {MIN_MATCHES} earlier matches")
        if int((s["team_id"] == t).sum()) < MIN_XG:
            why.append(f"{t}: fewer than {MIN_XG} 2026-27 matches with xG")
    return why


class _Timeout(Exception):
    pass


def _alarm(signum, frame):
    raise _Timeout(f"multileague exceeded {TIME_LIMIT_S} s")


def _claim() -> None:
    from . import ledger
    for d in DIVS:
        ledger.claim(FAMILY, d, ledger.season_range("2015-16", "2025-26"), "training")
    for d in LEDGER_TEST_DIVS:
        ledger.claim(FAMILY, d, [SEASON], "test")


def run(now: pd.Timestamp, fx: pd.DataFrame | None = None, fetch=None, path: Path = LOG,
        wf_path: Path = WF_CACHE, params: Path = PARAMS, load_history=None) -> list[dict]:
    """One A16 step. Returns the records written. `fx`, `fetch`, `load_history` and the paths are for tests."""
    _claim()
    fx = fixtures(now) if fx is None else fx
    ahead = fx["kickoff_utc"] - now
    fx = fx[(ahead >= MIN_AHEAD) & (ahead <= MAX_AHEAD)]
    done_keys = logged(path)
    fx = fx[[_key(r) not in done_keys for r in fx.to_dict("records")]]
    if fx.empty:
        return []
    cache = json.loads(wf_path.read_text()) if wf_path.exists() else {}
    hist_fn = load_history or history
    done_by_div, sides_by_div, cur_through, s2_by_div, theta_by_div = {}, {}, {}, {}, {}
    for div in DIVS:            # every division trains the pooled stage, not only those with a fixture due
        cur = current(div, now, fetch)
        hist = hist_fn(div)
        done = pd.concat([hist, cur], ignore_index=True)
        done = done[(done["status"] == "completed") & (done["kickoff_utc"] < now)].sort_values("kickoff_utc")
        done_by_div[div], sides_by_div[div] = done, _sides(cur[cur["kickoff_utc"] < now])
        c = cur[cur["status"] == "completed"]
        cur_through[div] = c["kickoff_utc"].max().isoformat() if len(c) else None
        walk_forward(div, done, sides_by_div[div], cache)
        _write(wf_path, json.dumps(cache) + "\n")         # progress survives a time-out
        theta_by_div[div] = s2_params(div, done, now, params) if (fx["division"] == div).any() or div in (
            json.loads(params.read_text()) if params.exists() else {}) else None
        if theta_by_div[div] is not None:
            s2_by_div[div] = s2_rates(done, theta_by_div[div])
    rows = stage2_rows(done_by_div, s2_by_div, cache, now)
    st = {"m0": fit_stage(rows, "log_d0"), "m0S2": fit_stage(rows, "log_s2")}
    from .shadow import _mult
    commit = subprocess.run(["git", "rev-parse", "--short", "HEAD"], cwd=ROOT, capture_output=True, text=True).stdout.strip()
    out = []
    for f in fx.sort_values(["kickoff_utc", "division", "home_id"]).to_dict("records"):
        div, h, a, ko = f["division"], f["home_id"], f["away_id"], pd.Timestamp(f["kickoff_utc"])
        done, sides = done_by_div[div], sides_by_div[div]
        rec = {"division": div, "home_id": h, "away_id": a, "home_team": f.get("home_team"), "away_team": f.get("away_team"),
               "kickoff_utc": ko.isoformat(), "logged_utc": now.isoformat(),
               "hours_before": round((ko - now).total_seconds() / 3600, 2), "results_through": cur_through[div],
               "git_commit": commit, "primary_set": div in LEDGER_TEST_DIVS}
        why = eligibility(done, sides, h, a, now)
        if why:
            out.append({**rec, "eligible": False, "excluded": why})
            continue
        dc = _dc(done, now)
        th = theta_by_div[div]
        d0 = dc.expected_goals(h, a, SEASON)
        s2 = next_s2(done, th, h, a, ko)
        feats = xg_features(sides, now, h, a)
        m0 = [d0[i] * _mult(st["m0"], feats[s]) for i, s in enumerate(("home", "away"))]
        m0s2 = [s2[i] * _mult(st["m0S2"], feats[s]) for i, s in enumerate(("home", "away"))]
        out.append({**rec, "eligible": True,
                    "candidates": {"m0": _hda(*m0, dc.rho), "m0S2": _hda(*m0s2, float(th[2])),
                                   "D0": _hda(*d0, dc.rho), "S2": _hda(*s2, float(th[2]))},
                    "rates": {"m0": m0, "m0S2": m0s2, "D0": list(d0), "S2": list(s2)},
                    "rho": {"D0": float(dc.rho), "S2": float(th[2])}, "xg_features": feats,
                    "stage2": st, "s2_theta": dict(zip(json.loads(params.read_text())[div]["names"], map(float, th)))})
    done_keys = logged(path)                         # re-read just before appending
    out = [r for r in out if _key(r) not in done_keys]
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("a") as fh:
        for r in out:
            fh.write(json.dumps(r, default=str) + "\n")
    return out


def log_multileague(now: pd.Timestamp | None = None, **kw) -> list[dict]:
    """The logger's entry point: run() under a time limit; any failure becomes an error line, never an exception."""
    now = (now or pd.Timestamp.now(tz="UTC")).floor("min")
    path = kw.get("path", LOG)
    t0 = time.time()
    old = signal.signal(signal.SIGALRM, _alarm) if hasattr(signal, "SIGALRM") else None
    if old is not None:
        signal.alarm(TIME_LIMIT_S)
    try:
        return run(now, **kw)
    except BaseException as e:  # noqa: BLE001 - A16 must never stop or alert the logger
        if isinstance(e, KeyboardInterrupt):
            raise
        err = f"{type(e).__name__}: {e}"[:300]
        last = path.read_text().splitlines()[-1] if path.exists() and path.stat().st_size else ""
        if json.loads(last).get("error") != err if last else True:   # one line per distinct error, not per run
            path.parent.mkdir(parents=True, exist_ok=True)
            with path.open("a") as fh:
                fh.write(json.dumps({"logged_utc": now.isoformat(), "error": err,
                                     "seconds": round(time.time() - t0, 1)}) + "\n")
        print(f"multileague skipped ({err})")
        return []
    finally:
        if old is not None:
            signal.alarm(0)
            signal.signal(signal.SIGALRM, old)
