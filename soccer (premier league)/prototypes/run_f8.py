"""Amendment A14 of docs/PROSPECTIVE_PROTOCOL.md (F8, the opponent's defensive XI): the one development run.

    python prototypes/run_f8.py

On PL 2025-26 only (ledger family F8, development). Reports the data check first, then for each
k in {300, 900, 2700}: (V2x + f_def_opp) - V2x on 2025-26 matches where both teams have a non-zero DEFXI.
The k with the lowest log-loss is chosen; if its difference is not below 0, F8 is withdrawn.

Implementation details A14 leaves open, fixed here before the fit:
  * "Earlier matches" = kickoff + RESULT_LAG (2.5 h) <= the matchday cutoff, as everywhere else.
  * A player's rating uses every earlier 2025-26 appearance with minutes > 0 (starts and sub
    appearances). 2024-25 has no def_contrib, so "current and previous season" is 2025-26 only here.
  * The team baseline is the mean of the block values at the team's previous 10 matches that had a
    block (each computed at its own cutoff).
  * Stage 2 is refitted monthly, as A14 states: the coefficients used for every matchday in a calendar
    month are fitted at that month's first evaluated matchday (rows known by then). V2x uses the same
    schedule, so the contrast is like for like. Every-matchday refits are reported beside it, descriptive.
  * Training rows outside 2025-26 have f_def_opp = 0 (A14).
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
from tabet import ledger  # noqa: E402
from tabet.experiments import (MIN_TRAIN_MATCHES, _fit_poisson, _probs, block_bootstrap,  # noqa: E402
                               per_match_logloss, run_variant)
from tabet.fpl import load_archive_season  # noqa: E402
from tabet.ingest import load_all  # noqa: E402
from tabet.store import RESULT_LAG  # noqa: E402

OUT = ROOT / "results" / "f8"
SEASON = "2025-26"
KS = (300, 900, 2700)
BASE_N, MIN_N = 10, 5
MIN_COVERAGE = 0.95
L2 = 100.0
ADJ = ["f_xgadj_att_90", "f_xgadj_def_opp_90"]
V2X = ADJ + ["f_xi_position", "f_backline_opp"]


def defxi(app: pd.DataFrame, cutoffs: pd.DataFrame, k: float) -> pd.DataFrame:
    """DEFXI per (match_id, team_id) for one k. cutoffs: match_id, cutoff_utc."""
    a = app[app["position"].isin(["DEF", "MID"])].merge(cutoffs, on="match_id")
    played = a[a["minutes"] > 0]
    starters = a[a["started"] == 1]
    blocks = []
    for cutoff, g in starters.groupby("cutoff_utc", sort=True):
        h = played[played["kickoff_utc"] + RESULT_LAG <= cutoff]
        if h.empty:
            continue
        tot = h.groupby("position")[["def_contrib", "minutes"]].sum()
        mu = tot["def_contrib"] / (tot["minutes"] / 90)
        pl = h.groupby(["player_code", "position"])[["def_contrib", "minutes"]].sum()
        for (mid, team), s in g.groupby(["match_id", "team_id"]):
            rel = []
            for p, q in zip(s["player_code"], s["position"]):
                dc, mins = pl.loc[(p, q)] if (p, q) in pl.index else (0.0, 0.0)
                r = (dc + (k / 90) * mu[q]) / (mins / 90 + k / 90)
                rel.append(r / mu[q])
            blocks.append({"match_id": mid, "team_id": team, "cutoff_utc": cutoff, "block": float(np.mean(rel))})
    b = pd.DataFrame(blocks).sort_values(["team_id", "cutoff_utc", "match_id"]).reset_index(drop=True)
    out = []
    for team, t in b.groupby("team_id"):
        vals = t["block"].to_numpy()
        for i, (mid, v) in enumerate(zip(t["match_id"], vals)):
            prev = vals[max(0, i - BASE_N):i]
            out.append({"match_id": mid, "team_id": team,
                        "defxi": float(np.log(v / prev.mean())) if len(prev) >= MIN_N else 0.0})
    return pd.DataFrame(out)


def run_monthly(rows: pd.DataFrame, cols: list[str], l2: float, seasons: tuple[str, ...]) -> pd.DataFrame:
    """run_variant with the stage-2 coefficients refitted at the first evaluated matchday of each month."""
    rows = rows.sort_values(["cutoff_utc", "match_id", "side"]).reset_index(drop=True)
    days = pd.Series(rows.loc[rows["season"].isin(seasons), "cutoff_utc"].unique()).sort_values()
    month = days.dt.strftime("%Y-%m")
    preds = []
    for _, ds in days.groupby(month):
        fit_at = ds.iloc[0]
        tr = rows[rows["kickoff_utc"] + RESULT_LAG <= fit_at]
        active = tr["match_id"].nunique() >= MIN_TRAIN_MATCHES
        if active:
            Xtr = tr[cols].astype(float)
            mu, sd = Xtr.mean(), Xtr.std().replace(0, 1).fillna(1)
            b = _fit_poisson(((Xtr.fillna(mu) - mu) / sd).to_numpy(), tr["log_dc"].to_numpy(), tr["goals"].to_numpy(float), l2)
        for cutoff in ds:
            te = rows[rows["cutoff_utc"] == cutoff]
            adj = b[0] + ((te[cols].astype(float).fillna(mu) - mu) / sd).to_numpy() @ b[1:] if active else 0.0
            t = te.assign(lam=np.exp(te["log_dc"].to_numpy() + adj))
            h = t[t["side"] == "H"].set_index("match_id")
            a = t[t["side"] == "A"].set_index("match_id").reindex(h.index)
            pr = _probs(h["lam"].to_numpy(), a["lam"].to_numpy(), h["rho"].to_numpy())
            preds.append(pd.DataFrame({"match_id": h.index, "season": h["season"].to_numpy(),
                                       "result": h["result"].to_numpy(), "kickoff_utc": h["kickoff_utc"].to_numpy(),
                                       "p_home": pr[:, 0], "p_draw": pr[:, 1], "p_away": pr[:, 2]}))
    return pd.concat(preds, ignore_index=True)


def contrast(a: pd.DataFrame, b: pd.DataFrame, keep: set) -> dict:
    a = a[a["match_id"].isin(keep)].sort_values("match_id").reset_index(drop=True)
    b = b[b["match_id"].isin(keep)].sort_values("match_id").reset_index(drop=True)
    la, lb = per_match_logloss(a), per_match_logloss(b)
    mean, lo, hi = block_bootstrap(la, lb, pd.to_datetime(a["kickoff_utc"], utc=True), 14)
    return {"n": len(a), "logloss": float(la.mean()), "base_logloss": float(lb.mean()), "mean": mean, "ci": [lo, hi]}


def main() -> None:
    ledger.claim("F8", "E0", [SEASON], "development")
    OUT.mkdir(parents=True, exist_ok=True)
    matches, _ = load_all(ROOT / "res")
    app = load_archive_season(SEASON, matches)
    st = app[(app["started"] == 1) & app["position"].isin(["DEF", "MID"])]
    coverage = float(st["def_contrib"].notna().mean())
    print(f"data check: {len(st)} DEF/MID starter rows in {SEASON}, {coverage:.1%} with def_contrib", flush=True)
    res = {"starter_rows": len(st), "coverage": coverage}
    if coverage < MIN_COVERAGE:
        res["outcome"] = "not run: coverage below 95%"
        (OUT / "results.json").write_text(json.dumps(res, indent=2))
        print(res["outcome"])
        return
    app = app.fillna({"def_contrib": 0.0})

    rows = pd.read_pickle(ROOT / "results/review_round2/rows.pkl")
    rows = rows[rows["season"] <= SEASON].copy()
    cut = rows[rows["season"] == SEASON][["match_id", "cutoff_utc"]].drop_duplicates()
    base_m = run_monthly(rows, V2X, L2, (SEASON,))
    base_d = run_variant(rows, V2X, L2, (SEASON,))
    res["k"] = {}
    for k in KS:
        dx = defxi(app, cut, k)
        r = rows.merge(dx.rename(columns={"team_id": "opponent_id", "defxi": "f_def_opp"}),
                       on=["match_id", "opponent_id"], how="left").fillna({"f_def_opp": 0.0})
        nz = dx[dx["defxi"] != 0].groupby("match_id")["team_id"].nunique()
        keep = set(nz[nz == 2].index)
        m = contrast(run_monthly(r, V2X + ["f_def_opp"], L2, (SEASON,)), base_m, keep)
        d = contrast(run_variant(r, V2X + ["f_def_opp"], L2, (SEASON,)), base_d, keep)
        sd = float(dx.loc[dx["defxi"] != 0, "defxi"].std())
        res["k"][k] = {"monthly": m, "every_matchday": d, "defxi_sd": sd}
        print(f"k={k:5d}  n={m['n']}  DEFXI sd {sd:.3f}  monthly: {m['mean']:+.5f} [{m['ci'][0]:+.5f}, {m['ci'][1]:+.5f}]"
              f"  | every matchday: {d['mean']:+.5f} [{d['ci'][0]:+.5f}, {d['ci'][1]:+.5f}]", flush=True)
    best = min(KS, key=lambda k: res["k"][k]["monthly"]["logloss"])
    diff = res["k"][best]["monthly"]["mean"]
    res["chosen_k"] = best
    res["outcome"] = "proceed: pKD is logged from the next kickoff record" if diff < 0 else "withdrawn: no gain over V2x at the chosen k"
    print(f"chosen k = {best}; difference {diff:+.5f} -> {res['outcome']}")
    (OUT / "results.json").write_text(json.dumps(res, indent=2, default=float))


if __name__ == "__main__":
    main()
