"""Kickoff records with confirmed lineups (docs/PROSPECTIVE_PROTOCOL.md, amendment A11). Descriptive only.

Called from every logger run. A fixture gets one record, in results/prospective/kickoff.jsonl, from the
first run that finds its kickoff 10-50 minutes ahead and RotoWire showing confirmed XIs for both teams:

    pK    V2x (the 24-hour pE model) with RotoWire's confirmed XIs, at this cutoff
    p0K   the lineup-free p0 at the same cutoff
    pKD   pK's stage plus the opponent's defensive XI, f_def_opp (amendment A14; failure -> def_error)
    pKN   pK's stage plus min(f_xi_position, 0)^2, a nonlinear weaker-XI penalty (amendment A15; failure -> nl_error)

The 24-hour log (log.jsonl), its candidates and the shadow log are never touched. Any failure is printed
and the logger carries on.
"""
from __future__ import annotations

import gzip
import json
import shutil
import subprocess
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parent.parent
LOG_DIR = ROOT / "results" / "prospective"
KICKOFF = LOG_DIR / "kickoff.jsonl"
MIN_BEFORE = pd.Timedelta(minutes=10)
MAX_BEFORE = pd.Timedelta(minutes=50)
SOURCE = "rotowire"


def _ko(x) -> str:
    return pd.Timestamp(x).tz_convert("UTC").isoformat()


def logged() -> set[tuple[int, str]]:
    if not KICKOFF.exists():
        return set()
    return {(int(r["fpl_fixture"]), _ko(r["kickoff_utc"])) for r in map(json.loads, KICKOFF.read_text().splitlines()) if r}


def due(now: pd.Timestamp, fixtures: pd.DataFrame) -> pd.DataFrame:
    """Fixtures kicking off 10-50 minutes after `now` that have no kickoff record yet."""
    ahead = fixtures["kickoff_utc"] - now
    d = fixtures[(ahead >= MIN_BEFORE) & (ahead <= MAX_BEFORE)]
    done = logged()
    return d[[(int(f), _ko(k)) not in done for f, k in zip(d["fpl_fixture"], d["kickoff_utc"])]]


def records(fc: dict, now: pd.Timestamp) -> list[dict]:
    """Kickoff records from a forecast run, only for fixtures with both XIs confirmed on RotoWire."""
    status = fc.get("lineup_status", {}).get(SOURCE, {})
    commit = fc.get("git_commit")
    out = []
    for f in fc["fixtures"]:
        w = f.get("with_lineups") or {}
        both = status.get(f["home_id"]) == "confirmed" and status.get(f["away_id"]) == "confirmed"
        if not both or SOURCE not in w.get("sources", {}):
            continue
        p = w["sources"][SOURCE]
        out.append({
            "fpl_fixture": f["fpl_fixture"], "gameweek": f["gameweek"], "kickoff_utc": f["kickoff_utc"],
            "logged_utc": now.isoformat(), "minutes_before": (pd.Timestamp(f["kickoff_utc"]) - now).total_seconds() / 60,
            "home_id": f["home_id"], "away_id": f["away_id"], "git_commit": commit,
            "candidates": {"pK": {k: p[k] for k in ("p_home", "p_draw", "p_away")},
                           "p0K": {k: f[k] for k in ("p_home", "p_draw", "p_away")}},
            "xg": {"pK": [p["xg_home"], p["xg_away"]], "p0K": [f["xg_home"], f["xg_away"]]},
            "lineup_codes": w.get("lineup_codes", {}).get(SOURCE, {}),
            "xi_features": w.get("xi_features", {}).get(SOURCE, {}),
            "components": f["components"], "xi_stage2": fc["xi_stage2"],
            "lineup_retrieved_utc": fc["lineup_sources"]["retrieved_utc"],
        })
    return out


def add_pkd(recs: list[dict], ctx: dict) -> None:
    """A14: pKD on each record, from the forecast run's context. Any failure is stored as def_error."""
    try:
        from . import defxi
        from .experiments import _fit_poisson
        from .forecast import ADJ, LIVE_SEASON, STAGE2_L2_XI, XI, _hda, _score_matrix
        app, pos = ctx["app"], ctx.get("pos_now", {})
        tr, hb = defxi.add_f_def_opp(ctx["rows"], app)
        cols = ADJ + XI + ["f_def_opp"]
        X = tr[cols].astype(float)
        mu, sd = X.mean(), X.std().replace(0, 1).fillna(1)
        b = _fit_poisson(((X.fillna(mu) - mu) / sd).to_numpy(), tr["log_dc"].to_numpy(), tr["goals"].to_numpy(float),
                         STAGE2_L2_XI)
        stage = {"cols": cols, "coef": [float(v) for v in b], "mean": [float(v) for v in mu], "sd": [float(v) for v in sd],
                 "l2": STAGE2_L2_XI, "k": defxi.K}
    except Exception as e:  # noqa: BLE001 - never let A14 stop a kickoff record
        for r in recs:
            r["def_error"] = f"{type(e).__name__}: {e}"
        return
    for r in recs:
        try:
            cutoff = pd.Timestamp(r["logged_utc"])
            codes = r["lineup_codes"]
            dx = {side: defxi.live_defxi(team, [(c, pos.get(c)) for c in codes[side]], app, hb, cutoff, LIVE_SEASON)
                  for side, team in (("home", r["home_id"]), ("away", r["away_id"]))}
            c, xf = r["components"], r["xi_features"]
            lam = []
            for side, s_, opp in (("home", "H", "away"), ("away", "A", "home")):
                f = xf[s_]
                x = np.array([*c[f"xgadj_{side}"], f["f_xi_position"],
                              mu["f_backline_opp"] if f["f_backline_opp"] is None else f["f_backline_opp"], dx[opp]])
                lam.append(c[f"dc_rate_{side}"] * np.exp(b[0] + ((x - mu.to_numpy()) / sd.to_numpy()) @ b[1:]))
            hda = _hda(_score_matrix(lam[0], lam[1], c["rho"]))
            r["candidates"]["pKD"] = {"p_home": hda[0], "p_draw": hda[1], "p_away": hda[2]}
            r["xg"]["pKD"] = [float(lam[0]), float(lam[1])]
            r["def_xi"] = dx
            r["def_stage2"] = stage
        except Exception as e:  # noqa: BLE001
            r["def_error"] = f"{type(e).__name__}: {e}"


def add_pkn(recs: list[dict], ctx: dict) -> None:
    """A15: pKN on each record (pK's stage plus f_xi_neg2, confirmed XIs). Any failure is stored as nl_error."""
    try:
        from . import lineup_nl
        st = lineup_nl.fit(ctx["rows"])
    except Exception as e:  # noqa: BLE001 - never let A15 stop a kickoff record
        for r in recs:
            r["nl_error"] = f"{type(e).__name__}: {e}"[:300]
        return
    for r in recs:
        try:
            p, lam = lineup_nl.probs(r["components"], r["xi_features"], st)
            r["candidates"]["pKN"] = p
            r["xg"]["pKN"] = lam
            r["nl_stage2"] = st
        except Exception as e:  # noqa: BLE001
            r["nl_error"] = f"{type(e).__name__}: {e}"[:300]


def log_kickoff(now: pd.Timestamp, fixtures: pd.DataFrame, forecast_fn=None) -> list[dict]:
    """Append kickoff records for fixtures now due (A11). Returns what was written."""
    d = due(now, fixtures)
    if d.empty:
        return []
    if forecast_fn is None:
        from .forecast import forecast as forecast_fn
    fc = forecast_fn(cutoff=now, fixture_ids=[int(i) for i in d["fpl_fixture"]], refresh=True, lineups=True)
    recs = records(fc, now)
    if recs:
        from .forecast import LAST_CONTEXT
        add_pkd(recs, LAST_CONTEXT)
        add_pkn(recs, LAST_CONTEXT)
    stamp = fc["lineup_sources"]["retrieved_utc"]
    page = ROOT / "data" / "raw" / "lineups" / SOURCE / f"{stamp}.html"
    if recs and page.exists():                          # keep the page the XIs came from
        raw = LOG_DIR / "raw" / f"{stamp}_{SOURCE}_kickoff.html.gz"
        raw.parent.mkdir(parents=True, exist_ok=True)
        with page.open("rb") as a, gzip.open(raw, "wb") as b:
            shutil.copyfileobj(a, b)
        for r in recs:
            r["raw_snapshot"] = str(raw.relative_to(ROOT))
    dirty = bool(subprocess.run(["git", "status", "--porcelain", "--", "tabet"], cwd=ROOT,
                                capture_output=True, text=True).stdout.strip())
    done = logged()                                     # re-read just before appending
    recs = [dict(r, code_dirty=dirty) for r in recs if (int(r["fpl_fixture"]), _ko(r["kickoff_utc"])) not in done]
    KICKOFF.parent.mkdir(parents=True, exist_ok=True)
    with KICKOFF.open("a") as fh:
        for r in recs:
            fh.write(json.dumps(r, default=str) + "\n")
    return recs
