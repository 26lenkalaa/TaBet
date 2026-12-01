"""Lineup-prediction study (LP): how good are the predicted XIs behind pE, what goes wrong, and would a
different way of combining the sources pick better XIs? Engineering diagnostics; outcome-free.

Usage: python prototypes/run_lineup_prediction.py [OUT_DIR]   (default results/lineup_prediction)

Uses only predicted XIs (results/prospective/log.jsonl, 24-hour primary records), FPL's actual starters
(event live data) and FPL availability flags stored in each record. It never reads match results, scores
or forecast log-losses, so it spends nothing from the live test: choosing a lineup rule by how many actual
starters it names is not fitting to outcomes. Forecast sensitivity is measured as how far pE's probabilities
sit from the kickoff forecast with the confirmed XI (pK), again without results.

Sections
  A  accuracy of each source and of combination rules (hits of 11, all-11 rate), per team-match
  B  error taxonomy for FFS and RotoWire: wrong picks that were flagged by FPL at forecast time, unresolved
     names, regulars rested vs new faces
  C  XI-strength error: f_xi_position predicted (each source, 24 h) vs confirmed (kickoff record), and the
     probability gap |pE - pK|, by size of the XI error
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "prototypes"))
from lineup_accuracy import actual_xis  # noqa: E402

OUT = Path(sys.argv[1]) if len(sys.argv) > 1 else ROOT / "results" / "lineup_prediction"
LOG = ROOT / "results" / "prospective" / "log.jsonl"
KO = ROOT / "results" / "prospective" / "kickoff.jsonl"
SRC = ("ffs", "rotowire", "fpl_proj", "fpl_proj_hist")
ORDER = ("rotowire", "ffs", "fpl_proj")          # tie-break order for the vote rules

recs = [json.loads(x) for x in LOG.read_text().splitlines() if x.strip()]
recs = [r for r in recs if r.get("horizon_h") == 24.0 and r.get("record_role", "primary") == "primary"]
gws = sorted({r["gameweek"] for r in recs})
actual, fx = actual_xis(gws)


def vote(xis: dict, side: str, drop: set, srcs=ORDER) -> list[int]:
    """11 players by number of sources naming them; ties broken by the first source in `srcs` that names them."""
    score: dict[int, tuple] = {}
    for rank, s in enumerate(srcs):
        for c in xis.get(s, {}).get(side, []) or []:
            c = int(c)
            if c < 0 or c in drop:
                continue
            v, best = score.get(c, (0, 99))
            score[c] = (v + 1, min(best, rank))
    return [c for c, _ in sorted(score.items(), key=lambda kv: (-kv[1][0], kv[1][1]))][:11]


rows, tax = [], []
for r in recs:
    xis = r.get("lineup_codes") or {}
    flags = {int(a["player_code"]): a for a in r.get("availability") or []}
    doubt = {c for c, a in flags.items() if (a.get("chance") if a.get("chance") is not None else 100) < 75}
    out_ = {c for c, a in flags.items() if (a.get("chance") if a.get("chance") is not None else 100) <= 25}
    for side, team in (("home", r["home_id"]), ("away", r["away_id"])):
        got = actual.get((r["fpl_fixture"], team))
        if got is None:
            continue
        preds = {s: [int(c) for c in xis[s][side]] for s in SRC if xis.get(s, {}).get(side)}
        if not {"ffs", "rotowire"} <= set(preds):
            continue
        preds["vote3"] = vote(xis, side, set())
        preds["vote3_drop_out"] = vote(xis, side, out_)
        preds["vote3_drop_doubt"] = vote(xis, side, doubt)
        preds["rotowire_drop_out"] = [c for c in preds["rotowire"] if c not in out_]
        preds["ffs_drop_out"] = [c for c in preds["ffs"] if c not in out_]
        both = set(preds["ffs"]) & set(preds["rotowire"])
        for s, p in preds.items():
            ps = set(p)
            rows.append({"gw": r["gameweek"], "fixture": r["fpl_fixture"], "team": team, "rule": s,
                         "n_pred": len(ps), "hits": len(ps & got), "agree_ffs_rw": len(both)})
        for s in ("ffs", "rotowire"):
            for c in set(preds[s]) - got:
                tax.append({"source": s, "team": team, "fixture": r["fpl_fixture"], "kind": "wrong_pick",
                            "unresolved": c < 0, "flagged": c in flags, "chance": (flags.get(c) or {}).get("chance"),
                            "other_source_agreed": c in set(preds["ffs" if s == "rotowire" else "rotowire"]),
                            "fpl_proj_agreed": c in set(preds.get("fpl_proj", []))})
            for c in got - set(preds[s]):
                tax.append({"source": s, "team": team, "fixture": r["fpl_fixture"], "kind": "missed_starter",
                            "unresolved": False, "flagged": c in flags, "chance": (flags.get(c) or {}).get("chance"),
                            "other_source_agreed": c in set(preds["ffs" if s == "rotowire" else "rotowire"]),
                            "fpl_proj_agreed": c in set(preds.get("fpl_proj", []))})
A = pd.DataFrame(rows)
T = pd.DataFrame(tax)
R = {"gameweeks": gws, "team_matches": int(A[A.rule == "ffs"].shape[0]),
     "note": "predicted vs actual starters only; no results, scores or log-losses are read"}

# ---- A: accuracy per rule, with a paired bootstrap of each rule against rotowire (team-match level, clustered by fixture)
acc = {}
base = A[A.rule == "rotowire"].set_index(["fixture", "team"])["hits"]
rng = np.random.default_rng(0)
for rule, g in A.groupby("rule"):
    g = g.set_index(["fixture", "team"])
    d = (g["hits"] - base.reindex(g.index)).dropna()
    fixtures = d.index.get_level_values(0).unique().to_numpy()
    bs = []
    for _ in range(2000):
        pick = rng.choice(fixtures, len(fixtures))
        bs.append(np.concatenate([d.loc[f].to_numpy() for f in pick]).mean())
    acc[rule] = {"mean_hits_of_11": round(float(g["hits"].mean()), 3), "all_11": int((g["hits"] == 11).sum()),
                 "n": int(len(g)), "mean_listed": round(float(g["n_pred"].mean()), 2),
                 "vs_rotowire": round(float(d.mean()), 3), "ci95": [round(float(np.percentile(bs, 2.5)), 3), round(float(np.percentile(bs, 97.5)), 3)]}
R["A_accuracy"] = dict(sorted(acc.items(), key=lambda kv: -kv[1]["mean_hits_of_11"]))
ag = A[A.rule == "ffs"]
R["A_when_sources_disagree"] = {
    f"agree {k}": {"n": int(len(g)), "rotowire": round(float(A[(A.rule == 'rotowire') & A.set_index(['fixture', 'team']).index.isin(g.set_index(['fixture', 'team']).index)]["hits"].mean()), 2)}
    for k, g in ag.groupby(pd.cut(ag["agree_ffs_rw"], [0, 8, 9, 10, 11], labels=["<=8", "9", "10", "11"]), observed=True)}

# ---- B: taxonomy
if len(T):
    tb = {}
    for (s, kind), g in T.groupby(["source", "kind"]):
        tb[f"{s} {kind}"] = {"n": int(len(g)), "per_team_match": round(len(g) / R["team_matches"], 2),
                             "flagged_by_fpl": int(g["flagged"].sum()), "unresolved_name": int(g["unresolved"].sum()),
                             "other_source_agreed": int(g["other_source_agreed"].sum()),
                             "fpl_proj_agreed": int(g["fpl_proj_agreed"].sum())}
    R["B_errors"] = tb
    fl = T[(T.kind == "wrong_pick") & T.flagged]
    R["B_flagged_wrong_picks_by_chance"] = fl.groupby("chance").size().astype(int).to_dict()

# ---- C: XI-strength error and forecast sensitivity (kickoff records)
ko = {}
if KO.exists():
    for x in KO.read_text().splitlines():
        if x.strip():
            k = json.loads(x)
            ko[int(k["fpl_fixture"])] = k
c_rows = []
for r in recs:
    k = ko.get(int(r["fpl_fixture"]))
    if not k or not k.get("xi_features"):
        continue
    pe, pk = r["candidates"].get("pE"), k["candidates"].get("pK")
    for s in ("ffs", "rotowire"):
        f24 = (r.get("xi_features") or {}).get(s)
        if not f24:
            continue
        for side in ("H", "A"):
            c_rows.append({"fixture": r["fpl_fixture"], "source": s, "side": side,
                           "xi_24h": f24[side]["f_xi_position"], "xi_confirmed": k["xi_features"][side]["f_xi_position"]})
    if pe and pk:
        c_rows.append({"fixture": r["fpl_fixture"], "source": "pE_vs_pK", "side": "-",
                       "prob_gap": max(abs(pe[q] - pk[q]) for q in ("p_home", "p_draw", "p_away"))})
C = pd.DataFrame(c_rows)
if len(C):
    xi = C[C.source != "pE_vs_pK"].copy()
    xi["err"] = xi["xi_24h"] - xi["xi_confirmed"]
    R["C_xi_error"] = {s: {"n": int(len(g)), "mean_abs_err": round(float(g["err"].abs().mean()), 4),
                           "sd_confirmed": round(float(g["xi_confirmed"].std()), 4),
                           "corr_24h_confirmed": round(float(g["xi_24h"].corr(g["xi_confirmed"])), 3),
                           "missed_weak_xi": int(((g["xi_confirmed"] < -0.05) & (g["xi_24h"] >= -0.05)).sum()),
                           "weak_xi_confirmed": int((g["xi_confirmed"] < -0.05).sum())}
                       for s, g in xi.groupby("source")}
    pg = C[C.source == "pE_vs_pK"]["prob_gap"]
    R["C_pE_vs_pK_maxprob_gap"] = {"n": int(len(pg)), "mean": round(float(pg.mean()), 4), "max": round(float(pg.max()), 4)}

OUT.mkdir(parents=True, exist_ok=True)
A.to_csv(OUT / "accuracy_rows.csv", index=False)
(OUT / "summary.json").write_text(json.dumps(R, indent=1, default=str) + "\n")
print(json.dumps(R, indent=1, default=str))
