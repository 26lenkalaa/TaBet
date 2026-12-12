"""LM2 development: lineup-disruption features added one at a time to the frozen V2x stage 2 (descriptive).

Usage: python prototypes/run_lm2_dev.py [OUT_DIR]   (default results/market_gap)

All seasons used here (PL 2022-23 -> 2025-26) are already spent, so this is development evidence only;
nothing here is confirmatory. Every candidate is fitted on match outcomes (goals); odds are not used.
Base: V2x = adjusted xG strength (half-life 90 d) + XI strength (position prior) + opponent back-line
regularity, stage-2 L2 100, walk-forward over matchdays (tabet.experiments.run_variant). Each candidate
adds ONE pre-specified block of side-level features, built only from FPL appearances before kickoff plus
the confirmed XI of the match itself (as V2x already uses):
  C1 nonlinear   min(f_xi_position, 0)^2  (extra penalty for a much weaker XI than usual)
  C2 max_loss    largest threat+creativity share (last 10 league matches) among the team's absent regulars
  C3 top3_loss   summed share of the team's top-3 regulars (by threat+creativity) who do not start
  C4 opp_def     opponent's absent DEF/GK regulars (count) and opponent goalkeeper change (0/1)
  C5 multi       1[two or more of the team's top-3 regulars absent]
  C6 rotation    starters changed vs the team's previous league XI, / 11
Regular = started >= 60% of the previous 10 league matches. Contrasts: Ck - V2x on dev (2022-24) and on
2024-26, 14-day block bootstrap; six candidates, so 99.17% (Bonferroni) intervals are also reported.
"""

import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
from tabet.experiments import (DEV_SEASONS, TEST_SEASONS, build_dataset, per_match_logloss,  # noqa: E402
                               run_variant)
from tabet.fpl import load_appearances  # noqa: E402
from tabet.ingest import load_all  # noqa: E402
from tabet.xg_strength import add_xg_strength  # noqa: E402

out = Path(sys.argv[1]) if len(sys.argv) > 1 else ROOT / "results" / "market_gap"
out.mkdir(parents=True, exist_ok=True)
m, _ = load_all(ROOT / "res")
app = load_appearances(m, ["2021-22", "2022-23", "2023-24", "2024-25", "2025-26"], "2026-27", refresh_live=False)
cache = out / "lm2_rows.pkl"
if cache.exists():
    rows = pd.read_pickle(cache)
else:
    rows, _ = build_dataset(m, app)
    rows = add_xg_strength(rows, app, (90.0,))
    rows.to_pickle(cache)
V2X = ["f_xgadj_att_90", "f_xgadj_def_opp_90", "f_xi_position", "f_backline_opp"]
L2 = 100.0

# ---- side-level lineup features from appearances known before kickoff
app = app.sort_values("kickoff_utc")
app["tc"] = app["threat"].fillna(0) + app["creativity"].fillna(0)
tm = {t: g.groupby("match_id", sort=False)["kickoff_utc"].first().sort_values() for t, g in app.groupby("team_id")}
by = {k: g for k, g in app.groupby(["team_id", "match_id"])}


def feats(team, mid):
    s = tm.get(team)
    cur = by.get((team, mid))
    if s is None or cur is None:
        return None
    prev = s[s < cur["kickoff_utc"].iloc[0]].tail(10)
    if len(prev) < 5:
        return None
    hist = pd.concat([by[(team, p)] for p in prev.index])
    xi = set(cur.loc[cur.started == 1, "player_code"])
    st = hist[hist.started == 1]
    share = st.groupby("player_code").size() / len(prev)
    regs = set(share[share >= 0.6].index)
    tc = hist.groupby("player_code")["tc"].sum()
    imp = tc / tc.sum() if tc.sum() > 0 else tc * 0
    absent = regs - xi
    top3 = [p for p in imp.sort_values(ascending=False).index if p in regs][:3]
    pos = st.drop_duplicates("player_code").set_index("player_code")["position"]
    gk_prev = st[(st.position == "GK") & st.match_id.isin(prev.index[-5:])].player_code.mode()
    gk_now = cur[(cur.started == 1) & (cur.position == "GK")].player_code
    last = set(by[(team, prev.index[-1])].query("started == 1").player_code)
    return {"max_loss": float(imp.reindex(list(absent)).fillna(0).max()) if absent else 0.0,
            "top3_loss": float(imp.reindex([p for p in top3 if p not in xi]).fillna(0).sum()),
            "top3_absent": sum(p not in xi for p in top3),
            "def_absent": sum(pos.get(p) in ("DEF", "GK") for p in absent),
            "gk_change": int(len(gk_prev) > 0 and len(gk_now) > 0 and gk_now.iloc[0] != gk_prev.iloc[0]),
            "rotation": (11 - len(xi & last)) / 11}


keys = rows[["match_id", "team_id", "opponent_id"]].drop_duplicates()
cache_f = {}
for mid, t, o in keys.itertuples(index=False):
    for x in (t, o):
        if (x, mid) not in cache_f:
            cache_f[(x, mid)] = feats(x, mid)


def col(name, who):
    ids = rows["team_id"] if who == "own" else rows["opponent_id"]
    return [(cache_f.get((x, mid)) or {}).get(name, np.nan) for x, mid in zip(ids, rows["match_id"])]


rows["c1_xi_neg2"] = np.minimum(rows["f_xi_position"], 0) ** 2
rows["c2_max_loss"] = col("max_loss", "own")
rows["c3_top3_loss"] = col("top3_loss", "own")
rows["c4_opp_def_absent"] = col("def_absent", "opp")
rows["c4_opp_gk_change"] = col("gk_change", "opp")
rows["c5_multi"] = (pd.Series(col("top3_absent", "own")) >= 2).astype(float).where(pd.Series(col("top3_absent", "own")).notna()).to_numpy()
rows["c6_rotation"] = col("rotation", "own")
CANDS = {"C1 nonlinear": ["c1_xi_neg2"], "C2 max_loss": ["c2_max_loss"], "C3 top3_loss": ["c3_top3_loss"],
         "C4 opp_def": ["c4_opp_def_absent", "c4_opp_gk_change"], "C5 multi": ["c5_multi"], "C6 rotation": ["c6_rotation"]}
cov = {c: float(rows[c].notna().mean()) for cs in CANDS.values() for c in cs}

# ---- reproduce V2x, then each candidate
led = pd.read_csv(ROOT / "results/xg_strength/ledger.csv")
R = {"feature_coverage": cov, "splits": {}}
rng = np.random.default_rng(0)


def block_ci(d, ko, levels=(95, 99.1667)):
    blk = ((ko - ko.min()).dt.days // 14).to_numpy()
    u, inv = np.unique(blk, return_inverse=True)
    sums, cnt = np.bincount(inv, d), np.bincount(inv)
    pick = np.random.default_rng(0).integers(0, len(u), (2000, len(u)))
    bs = sums[pick].sum(1) / cnt[pick].sum(1)
    return {f"ci{lv:g}": [round(float(np.percentile(bs, (100 - lv) / 2)), 5), round(float(np.percentile(bs, 100 - (100 - lv) / 2)), 5)]
            for lv in levels}


for split, seasons in (("dev 2022-24", DEV_SEASONS), ("2024-26", TEST_SEASONS)):
    base = run_variant(rows, V2X, L2, seasons)
    ref = led[(led.variant == "V2x XI strength with adjusted xG") & led.season.isin(seasons)].set_index("match_id")["p_home"]
    chk = float(np.abs(base.set_index("match_id")["p_home"].reindex(ref.index) - ref).max())
    llb = per_match_logloss(base)
    ko = pd.to_datetime(base["kickoff_utc"], utc=True)
    res = {"V2x_reproduction_max_abs_diff": chk, "V2x_log_loss": round(float(llb.mean()), 5), "n": len(base), "contrasts": {}}
    for name, cs in CANDS.items():
        pr = run_variant(rows, V2X + cs, L2, seasons).set_index("match_id").reindex(base["match_id"]).reset_index()
        d = per_match_logloss(pr) - llb
        res["contrasts"][name] = {"gain": round(float(d.mean()), 5), **block_ci(d, ko)}
        print(split, name, res["contrasts"][name], flush=True)
    R["splits"][split] = res
(out / "lm2_dev.json").write_text(json.dumps(R, indent=1))
print(json.dumps(R, indent=1))

# ---- C1 secondary comparisons (descriptive): by lineup deviation and by historical market movement
from tabet.experiments import block_bootstrap  # noqa: E402
from tabet.odds_archive import shin  # noqa: E402
_, odds = load_all(ROOT / "res")
od = odds.drop_duplicates("match_id").set_index("match_id")
dev_x = rows.groupby("match_id")["f_xi_position"].min()          # the weaker of the two XIs vs usual
sec = {}
for split, seasons in (("dev 2022-24", DEV_SEASONS), ("2024-26", TEST_SEASONS)):
    base = run_variant(rows, V2X, L2, seasons).set_index("match_id")
    c1 = run_variant(rows, V2X + CANDS["C1 nonlinear"], L2, seasons).set_index("match_id").reindex(base.index)
    d = pd.Series(per_match_logloss(c1.reset_index()) - per_match_logloss(base.reset_index()), index=base.index)
    ko = pd.to_datetime(base["kickoff_utc"], utc=True)
    dx = dev_x.reindex(base.index)
    ok = base.index.isin(od.dropna(subset=["PSH", "PSCH"]).index)
    mv = pd.Series(np.nan, index=base.index)
    for i in base.index[ok]:
        a, c = shin(od.loc[i, ["PSH", "PSD", "PSA"]].to_numpy(float)), shin(od.loc[i, ["PSCH", "PSCD", "PSCA"]].to_numpy(float))
        mv[i] = np.abs(c - a).max()
    q = 0.0506   # top-10% threshold from run_market_gap.py (pooled 2022-26)
    out_s = {}
    for lab, mask in (("XI much weaker than usual (lowest quartile)", dx <= dx.quantile(0.25)),
                      ("other matches", dx > dx.quantile(0.25)), ("big market move (diagnostic only)", mv >= q)):
        mask = mask.to_numpy() if hasattr(mask, "to_numpy") else mask
        g, lo, hi = block_bootstrap(d[mask].to_numpy(), np.zeros(mask.sum()), ko[mask].reset_index(drop=True), 14)
        out_s[lab] = {"n": int(mask.sum()), "gain": round(g, 5), "ci95": [round(lo, 5), round(hi, 5)]}
    sec[split] = out_s
    print(split, out_s, flush=True)
R["c1_secondary"] = sec
(out / "lm2_dev.json").write_text(json.dumps(R, indent=1))
