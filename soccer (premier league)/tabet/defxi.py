"""The opponent's defensive XI (F8, docs/PROSPECTIVE_PROTOCOL.md amendment A14), k = 2700 from the A14
development run (prototypes/run_f8.py).

Player rating, from FPL's per-match `def_contrib` in the current and previous season, earlier matches only:
    r_p = (sum def_contrib + (k/90) mu_q) / (sum minutes/90 + k/90),   relative rating r_p / mu_q
for starting DEF and MID (FPL position for that season). A team's block is the mean relative rating of its
starting DEF and MID; DEFXI = log(block / mean of the team's previous 10 blocks), 0 with fewer than 5.
A placeholder code for an unresolved name (negative) has no position and is left out of the block.
"""
from __future__ import annotations

import numpy as np
import pandas as pd

from .store import RESULT_LAG

K = 2700.0
BASE_N, MIN_N = 10, 5
POSITIONS = ("DEF", "MID")
FIRST_SEASON = "2025-26"          # the first season with def_contrib


def prev_season(s: str) -> str:
    y = int(s[:4]) - 1
    return f"{y}-{(y + 1) % 100:02d}"


def _state(played: pd.DataFrame, cutoff: pd.Timestamp, season: str):
    h = played[played["season"].isin([season, prev_season(season)]) & (played["kickoff_utc"] + RESULT_LAG <= cutoff)]
    if h.empty:
        return None
    tot = h.groupby("position")[["def_contrib", "minutes"]].sum()
    mu = (tot["def_contrib"] / (tot["minutes"] / 90)).to_dict()
    pl = h.groupby(["player_code", "position"])[["def_contrib", "minutes"]].sum()
    return mu, dict(zip(pl.index, pl.to_numpy()))


def block(xi: list[tuple[int, str]], state, k: float = K) -> float:
    """Mean relative rating of the DEF and MID in an XI of (player_code, position); NaN if none or no state."""
    if state is None:
        return np.nan
    mu, pl = state
    rel = []
    for p, q in xi:
        if q not in POSITIONS or not mu.get(q):
            continue
        dc, mins = pl.get((p, q), (0.0, 0.0))
        rel.append((dc + (k / 90) * mu[q]) / (mins / 90 + k / 90) / mu[q])
    return float(np.mean(rel)) if rel else np.nan


def _played(app: pd.DataFrame) -> pd.DataFrame:
    a = app[app["position"].isin(POSITIONS) & (app["season"] >= FIRST_SEASON)]
    return a[(a["minutes"] > 0) & a["def_contrib"].notna()]


def history_blocks(app: pd.DataFrame, rows: pd.DataFrame, k: float = K) -> pd.DataFrame:
    """Blocks of the actual starting XIs for every (match_id, team_id) in `rows` from FIRST_SEASON on."""
    played = _played(app)
    r = rows[rows["season"] >= FIRST_SEASON][["match_id", "team_id", "cutoff_utc", "season"]].drop_duplicates(["match_id", "team_id"])
    st = app[(app["started"] == 1) & app["position"].isin(POSITIONS)].merge(r, on=["match_id", "team_id"],
                                                                             suffixes=("_app", ""))
    out = []
    for (cutoff, season), g in st.groupby(["cutoff_utc", "season"], sort=True):
        s = _state(played, cutoff, season)
        for (mid, team), x in g.groupby(["match_id", "team_id"]):
            b = block(list(zip(x["player_code"], x["position"])), s, k)
            if np.isfinite(b):
                out.append({"match_id": mid, "team_id": team, "cutoff_utc": cutoff, "block": b})
    return pd.DataFrame(out, columns=["match_id", "team_id", "cutoff_utc", "block"])


def _defxi(b: float, prev: np.ndarray) -> float:
    if not np.isfinite(b) or len(prev) < MIN_N:
        return 0.0
    return float(np.log(b / prev.mean()))


def history_defxi(blocks: pd.DataFrame) -> pd.DataFrame:
    """DEFXI per (match_id, team_id) from the team's previous BASE_N blocks."""
    out = []
    for team, t in blocks.sort_values(["team_id", "cutoff_utc", "match_id"]).groupby("team_id"):
        v = t["block"].to_numpy()
        out += [{"match_id": m, "team_id": team, "defxi": _defxi(v[i], v[max(0, i - BASE_N):i])}
                for i, m in enumerate(t["match_id"])]
    return pd.DataFrame(out, columns=["match_id", "team_id", "defxi"])


def add_f_def_opp(rows: pd.DataFrame, app: pd.DataFrame, k: float = K) -> tuple[pd.DataFrame, pd.DataFrame]:
    """rows with f_def_opp (0 before FIRST_SEASON and where undefined), and the history blocks."""
    hb = history_blocks(app, rows, k)
    dx = history_defxi(hb).rename(columns={"team_id": "opponent_id", "defxi": "f_def_opp"})
    out = rows.merge(dx, on=["match_id", "opponent_id"], how="left")
    out["f_def_opp"] = out["f_def_opp"].fillna(0.0)
    return out, hb


def live_defxi(team: str, xi: list[tuple[int, str]], app: pd.DataFrame, blocks: pd.DataFrame,
               cutoff: pd.Timestamp, season: str, k: float = K) -> float:
    """DEFXI of a team's XI for a match after `cutoff`, against its previous blocks."""
    b = block(xi, _state(_played(app), cutoff, season), k)
    prev = blocks[(blocks["team_id"] == team) & (blocks["cutoff_utc"] < cutoff)].sort_values("cutoff_utc")["block"]
    return _defxi(b, prev.to_numpy()[-BASE_N:])
