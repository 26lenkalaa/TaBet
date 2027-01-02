"""Market-gap research, phase I + LM1 + DR1 diagnostics + lineup-response check (descriptive; no holdout).

Usage: python prototypes/run_market_gap.py [OUT_DIR]   (default results/market_gap)

What this is: hypothesis-generating analysis of WHERE the confirmed-XI model (V2x, walk-forward ledger
results/xg_strength/ledger.csv) loses log-loss to Pinnacle, on PL 2022-23 -> 2025-26. All of these
seasons are already spent (V2x's dev 2022-24 and test 2024-26), so nothing here confirms anything.
Odds are a benchmark and a diagnostic grouping only: they never enter a model, a feature or a fit
target. The only things fitted here (lineup-response scale k, draw multiplier) are fitted on outcomes.

Odds (football-data): PS* = Pinnacle "pre-closing", collected Friday afternoon for weekend fixtures and
Tuesday afternoon for midweek ones; PSC* = Pinnacle closing. Margin removal: Shin (headline), with
proportional and power as checks. Movement = max |PSC - PS| over H/D/A (also total variation).
Intervals: 14-day calendar-block bootstrap (2,000 resamples, seed 0) and a matchday-cluster bootstrap.
"""

import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.optimize import minimize, minimize_scalar
from scipy.stats import poisson

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
from tabet.experiments import block_bootstrap  # noqa: E402
from tabet.fpl import load_appearances  # noqa: E402
from tabet.ingest import load_all  # noqa: E402
from tabet.odds_archive import shin  # noqa: E402

out_dir = Path(sys.argv[1]) if len(sys.argv) > 1 else ROOT / "results" / "market_gap"
out_dir.mkdir(parents=True, exist_ok=True)
COLS = ["p_home", "p_draw", "p_away"]
SEASONS = ["2022-23", "2023-24", "2024-25", "2025-26"]
R = {}  # everything written to results.json

# ---------------------------------------------------------------- data
m, odds = load_all(ROOT / "res")
mi = m.drop_duplicates("match_id").set_index("match_id")
led = pd.read_csv(ROOT / "results/xg_strength/ledger.csv", parse_dates=["kickoff_utc"])
VAR = {"V0": "V0 Dixon-Coles", "V1x": "V1x adjusted xG strength (replaces raw)", "V2x": "V2x XI strength with adjusted xG"}
F = {k: led[led.variant == v].drop_duplicates("match_id").set_index("match_id") for k, v in VAR.items()}
od = odds.drop_duplicates("match_id").set_index("match_id")


def power(o):
    q = 1.0 / np.asarray(o, float)
    lo, hi = 1.0, 3.0
    for _ in range(80):
        k = (lo + hi) / 2
        lo, hi = (k, hi) if (q ** k).sum() > 1 else (lo, k)
    p = q ** ((lo + hi) / 2)
    return p / p.sum()


def proportional(o):
    q = 1.0 / np.asarray(o, float)
    return q / q.sum()


def mkt(prefix, fn):
    a = od[[f"{prefix}H", f"{prefix}D", f"{prefix}A"]].dropna()
    return pd.DataFrame(np.vstack([fn(r) for r in a.to_numpy(float)]), index=a.index, columns=COLS)


METHODS = {"shin": shin, "proportional": proportional, "power": power}
MK = {(pre, meth): mkt(pre, fn) for pre in ("PS", "PSC") for meth, fn in METHODS.items()}

v2 = F["V2x"][F["V2x"].season.isin(SEASONS)]
incl = []
for se in SEASONS:
    s_ids = v2.index[v2.season == se]
    incl.append({"season": se, "v2x_forecasts": len(s_ids), "with_PS": int(s_ids.isin(MK["PS", "shin"].index).sum()),
                 "with_PSC": int(s_ids.isin(MK["PSC", "shin"].index).sum())})
R["inclusion"] = incl
ids = v2.index[v2.index.isin(MK["PS", "shin"].index) & v2.index.isin(MK["PSC", "shin"].index)
               & v2.index.isin(F["V1x"].index) & v2.index.isin(F["V0"].index)]
b = v2.loc[ids, ["season", "result", "kickoff_utc", "lam_home", "lam_away"]].sort_values("kickoff_utc")
ids = b.index
n = len(ids)
y = b.result.map({"H": 0, "D": 1, "A": 2}).to_numpy()
r_ = np.arange(n)
P = {k: F[k].loc[ids, COLS].to_numpy(float) for k in F}
for (pre, meth), df in MK.items():
    P[f"{pre}_{meth}"] = df.loc[ids].to_numpy()
P["PS"], P["PSC"] = P["PS_shin"], P["PSC_shin"]
L = {k: -np.log(v[r_, y]) for k, v in P.items()}
ko = b.kickoff_utc.reset_index(drop=True)
local_day = b.kickoff_utc.dt.tz_convert("Europe/London").dt.date.to_numpy()
season = b.season.to_numpy()


def cluster_boot(d, clusters, reps=2000, seed=0):
    u, inv = np.unique(clusters, return_inverse=True)
    sums, cnt = np.bincount(inv, d), np.bincount(inv)
    pick = np.random.default_rng(seed).integers(0, len(u), (reps, len(u)))
    bs = sums[pick].sum(1) / cnt[pick].sum(1)
    return float(np.percentile(bs, 2.5)), float(np.percentile(bs, 97.5))


def gap(mask, a="V2x", c="PSC"):
    mask = np.asarray(mask, bool)
    d = L[a][mask] - L[c][mask]
    mean, lo, hi = block_bootstrap(L[a][mask], L[c][mask], ko[mask].reset_index(drop=True), 14)
    clo, chi = cluster_boot(d, local_day[mask])
    return {"n": int(mask.sum()), "gap": round(mean, 5), "ci14": [round(lo, 5), round(hi, 5)],
            "ci_matchday": [round(clo, 5), round(chi, 5)], "share_of_total": round(d.sum() / (L[a] - L[c]).sum(), 3)}


ALL = np.ones(n, bool)
R["headline"] = {"V2x-PSC": gap(ALL), "V2x-PS": gap(ALL, c="PS"), "PS-PSC": gap(ALL, a="PS"),
                 "V1x-PSC": gap(ALL, a="V1x"), "V0-PSC": gap(ALL, a="V0"),
                 "by_season": {se: gap(season == se) for se in SEASONS}}

# ---------------------------------------------------------------- phase I: movement definitions
move_max = np.abs(P["PSC"] - P["PS"]).max(1)
move_tv = np.abs(P["PSC"] - P["PS"]).sum(1) / 2


def groups(move, qs=(0.5, 0.9)):
    q = np.quantile(move, qs)
    edges = np.r_[-np.inf, q, np.inf]
    return np.digitize(move, q), edges


def by_group(move, qs=(0.5, 0.9), a="V2x", c="PSC"):
    g, edges = groups(move, qs)
    return [{"group": i, "range": [round(float(edges[i]), 4), round(float(edges[i + 1]), 4)], **gap(g == i, a, c)}
            for i in range(len(qs) + 1)]


big = move_max >= np.quantile(move_max, 0.9)
quiet = move_max < np.quantile(move_max, 0.5)
R["phase1"] = {
    "friday_definition": "football-data PS* = Pinnacle pre-closing: Friday afternoon for weekend fixtures, Tuesday afternoon for midweek",
    "move_max_halves_top10": by_group(move_max),
    "move_tv_halves_top10": by_group(move_tv),
    "move_max_quintiles": by_group(move_max, (0.2, 0.4, 0.6, 0.8)),
    "V2x_minus_FRIDAY_by_move": by_group(move_max, a="V2x", c="PS"),
    "FRIDAY_minus_CLOSE_by_move": by_group(move_max, a="PS", c="PSC"),
    "V1x_minus_CLOSE_by_move": by_group(move_max, a="V1x", c="PSC"),
}
# within-season quantiles
gs = np.zeros(n, int)
for se in SEASONS:
    k = season == se
    gs[k] = groups(move_max[k])[0]
R["phase1"]["move_max_within_season"] = [{"group": i, **gap(gs == i)} for i in range(3)]
# margin methods
R["phase1"]["margin_methods"] = {}
for meth in METHODS:
    mm = np.abs(P[f"PSC_{meth}"] - P[f"PS_{meth}"]).max(1)
    g, _ = groups(mm)
    R["phase1"]["margin_methods"][meth] = {"all": gap(ALL, c=f"PSC_{meth}"),
                                          "groups": [gap(g == i, c=f"PSC_{meth}") for i in range(3)]}
# weekday vs weekend horizon
wd = b.kickoff_utc.dt.tz_convert("Europe/London").dt.dayofweek.to_numpy()   # Mon=0
midweek = np.isin(wd, [1, 2, 3])
R["phase1"]["weekend_vs_midweek"] = {
    "weekend (Fri-Mon)": {**gap(~midweek), "mean_move": round(float(move_max[~midweek].mean()), 4),
                          "share_big": round(float(big[~midweek].mean()), 3)},
    "midweek (Tue-Thu)": {**gap(midweek), "mean_move": round(float(move_max[midweek].mean()), 4),
                          "share_big": round(float(big[midweek].mean()), 3)},
    "monday_only": {**gap(wd == 0), "mean_move": round(float(move_max[wd == 0].mean()), 4)},
}
# direction: did the close move toward TaBet's position (relative to Friday) or away from it?
d_mkt, d_tab = P["PSC"] - P["PS"], P["V2x"] - P["PS"]
toward = (d_mkt * d_tab).sum(1) > 0
mv = move_max >= np.quantile(move_max, 0.5)
fav = P["PS"].argmax(1)
fav_up = d_mkt[r_, fav] > 0
draw_up = d_mkt[:, 1] > 0
R["phase1"]["direction"] = {
    "moved_toward_tabet (top half moves)": gap(mv & toward), "moved_away_from_tabet (top half moves)": gap(mv & ~toward),
    "favourite_shortened (top half)": gap(mv & fav_up), "favourite_drifted (top half)": gap(mv & ~fav_up),
    "draw_shortened (top half)": gap(mv & draw_up), "draw_drifted (top half)": gap(mv & ~draw_up),
}
# continuous slope of the per-match gap on movement, block-bootstrapped
d_all = L["V2x"] - L["PSC"]
blk = ((ko - ko.min()).dt.days // 14).to_numpy()
ub = np.unique(blk)
rng = np.random.default_rng(0)
slopes = []
for _ in range(2000):
    pick = rng.choice(ub, len(ub))
    idx = np.concatenate([np.flatnonzero(blk == u) for u in pick])
    slopes.append(np.polyfit(move_max[idx], d_all[idx], 1)[0])
R["phase1"]["slope_gap_per_0.10_move"] = {"est": round(float(np.polyfit(move_max, d_all, 1)[0]) * 0.1, 5),
                                          "ci": [round(float(np.percentile(slopes, 2.5)) * 0.1, 5),
                                                 round(float(np.percentile(slopes, 97.5)) * 0.1, 5)]}

# ---------------------------------------------------------------- LM1: lineup features known at kickoff
app = load_appearances(m, ["2021-22", "2022-23", "2023-24", "2024-25", "2025-26"], "2026-27", refresh_live=False)
app = app.sort_values("kickoff_utc")
app["tc"] = app["threat"].fillna(0) + app["creativity"].fillna(0)
EURO = {"2022-23": {"man_city", "liverpool", "chelsea", "tottenham", "arsenal", "man_united", "west_ham"},
        "2023-24": {"man_city", "arsenal", "man_united", "newcastle", "liverpool", "brighton", "west_ham", "aston_villa"},
        "2024-25": {"man_city", "arsenal", "liverpool", "aston_villa", "tottenham", "man_united", "chelsea"},
        "2025-26": {"liverpool", "arsenal", "man_city", "chelsea", "newcastle", "tottenham", "aston_villa",
                    "nottm_forest", "crystal_palace"}}
team_ids = set(app.team_id.unique())
unknown_euro = sorted({t for s in EURO.values() for t in s} - team_ids)
R["lm1_euro_ids_not_in_data"] = unknown_euro
team_matches = {t: g.groupby("match_id", sort=False).agg(ko=("kickoff_utc", "first")).sort_values("ko")
                for t, g in app.groupby("team_id")}
by_tm = {k: g for k, g in app.groupby(["team_id", "match_id"])}


def side_feats(team, mid, kickoff, se):
    tm = team_matches[team]
    prev = tm[tm.ko < kickoff].tail(10)
    cur = by_tm.get((team, mid))
    if cur is None or len(prev) < 5:
        return None
    hist = pd.concat([by_tm[(team, p)] for p in prev.index])
    xi = set(cur.loc[cur.started == 1, "player_code"])
    starts = hist[hist.started == 1].groupby("player_code").size() / len(prev)
    regs = set(starts[starts >= 0.6].index)
    tc = hist.groupby("player_code")["tc"].sum()
    imp = (tc / tc.sum()) if tc.sum() > 0 else tc * 0
    absent = regs - xi
    newcomers = xi - regs
    last_xi = set(by_tm[(team, prev.index[-1])].query("started == 1").player_code)
    gk_hist = hist[(hist.started == 1) & (hist.position == "GK")]
    modal_gk = gk_hist[gk_hist.match_id.isin(prev.index[-5:])].player_code.mode()
    gk_now = cur[(cur.started == 1) & (cur.position == "GK")].player_code
    ndef = hist[(hist.started == 1) & (hist.position == "DEF") & hist.match_id.isin(prev.index[-5:])].groupby("match_id").size()
    ndef_now = int(((cur.started == 1) & (cur.position == "DEF")).sum())
    top3 = set(imp.sort_values(ascending=False).index[:3]) & regs
    return {"absent_regulars": len(absent), "absent_importance": float(imp.reindex(list(absent)).fillna(0).sum()),
            "absent_top3": len(top3 - xi), "newcomer_importance": float(imp.reindex(list(newcomers)).fillna(0).sum()),
            "max_absent_importance": float(imp.reindex(list(absent)).fillna(0).max()) if absent else 0.0,
            "changes_vs_last": 11 - len(xi & last_xi),
            "gk_change": int(len(modal_gk) > 0 and len(gk_now) > 0 and gk_now.iloc[0] != modal_gk.iloc[0]),
            "def_count_change": int(len(ndef) > 0 and ndef_now != int(ndef.mode().iloc[0])),
            "rest_days": float((kickoff - prev.ko.iloc[-1]).total_seconds() / 86400),
            "europe": int(team in EURO.get(se, set()))}


feat_rows = []
for mid in ids:
    h, a, k0, se = mi.at[mid, "home_id"], mi.at[mid, "away_id"], b.at[mid, "kickoff_utc"], b.at[mid, "season"]
    fh, fa = side_feats(h, mid, k0, se), side_feats(a, mid, k0, se)
    row = {"match_id": mid}
    for pre, f in (("h_", fh), ("a_", fa)):
        for kk, vv in (f or {}).items():
            row[pre + kk] = vv
    feat_rows.append(row)
FE = pd.DataFrame(feat_rows).set_index("match_id").reindex(ids)
for c in ["absent_regulars", "absent_importance", "absent_top3", "changes_vs_last", "gk_change", "def_count_change",
          "europe", "newcomer_importance", "max_absent_importance"]:
    FE[c] = FE[f"h_{c}"] + FE[f"a_{c}"] if c not in ("max_absent_importance",) else FE[["h_" + c, "a_" + c]].max(1)
FE["rest_gap"] = (FE["h_rest_days"] - FE["a_rest_days"]).abs()
FE["min_rest"] = FE[["h_rest_days", "a_rest_days"]].min(1)
FE["lineup_response"] = np.abs(P["V2x"] - P["V1x"]).max(1)
FE["any_flag"] = ((FE["absent_top3"] > 0) | (FE["gk_change"] > 0) | (FE["changes_vs_last"] >= 6)).astype(int)
FEATS = ["absent_regulars", "absent_importance", "max_absent_importance", "absent_top3", "newcomer_importance",
         "changes_vs_last", "gk_change", "def_count_change", "europe", "min_rest", "rest_gap", "lineup_response", "any_flag"]
R["lm1_feature_coverage"] = int(FE["absent_regulars"].notna().sum())

# matched quiet controls: same season, nearest on lineup-free expected-goal difference and total (V1x rates)
lam1 = F["V1x"].loc[ids, ["lam_home", "lam_away"]].to_numpy(float)
egd, tot = lam1[:, 0] - lam1[:, 1], lam1.sum(1)
Z = np.c_[(egd - egd.mean()) / egd.std(), (tot - tot.mean()) / tot.std()]
used, pairs = set(), []
for i in np.flatnonzero(big):
    cand = np.flatnonzero(quiet & (season == season[i]))
    cand = [j for j in cand if j not in used]
    j = cand[int(np.argmin(((Z[cand] - Z[i]) ** 2).sum(1)))]
    used.add(j)
    pairs.append((i, j))
bi, ci = np.array([p[0] for p in pairs]), np.array([p[1] for p in pairs])


def diff_ci(x_big, x_ctl, reps=2000):
    d = x_big - x_ctl
    ok = ~np.isnan(d)
    d = d[ok]
    bs = np.random.default_rng(0).choice(d, (reps, len(d))).mean(1)
    return {"big": round(float(np.nanmean(x_big)), 4), "control": round(float(np.nanmean(x_ctl)), 4),
            "diff": round(float(d.mean()), 4), "ci": [round(float(np.percentile(bs, 2.5)), 4), round(float(np.percentile(bs, 97.5)), 4)]}


R["lm1_matched"] = {"pairs": len(pairs),
                    "balance": {"egd": diff_ci(egd[bi], egd[ci]), "total": diff_ci(tot[bi], tot[ci])},
                    "features": {f: diff_ci(FE[f].to_numpy(float)[bi], FE[f].to_numpy(float)[ci]) for f in FEATS},
                    "gap_big": gap(np.isin(r_, bi)), "gap_controls": gap(np.isin(r_, ci))}


# feature -> TaBet error (V2x - PSC), all matches and within big moves; split at the feature's median/flag
def split_gap(f, mask):
    x = FE[f].to_numpy(float)
    ok = mask & ~np.isnan(x)
    thr = 0.5 if set(np.unique(x[ok])) <= {0, 1} else np.nanmedian(x[ok])
    hi = ok & (x > thr)
    lo = ok & (x <= thr)
    if hi.sum() < 20 or lo.sum() < 20:
        return {"threshold": thr, "n_hi": int(hi.sum()), "n_lo": int(lo.sum())}
    return {"threshold": round(float(thr), 4), "high": gap(hi), "low": gap(lo)}


R["lm1_error_by_feature_all"] = {f: split_gap(f, ALL) for f in FEATS}
R["lm1_error_by_feature_bigmoves"] = {f: split_gap(f, big) for f in FEATS}
R["lm1_unexplained_big_moves"] = {"no_flag_share": round(float(1 - FE["any_flag"].to_numpy()[big].mean()), 3),
                                  "no_flag_gap": gap(big & (FE["any_flag"].to_numpy() == 0)),
                                  "flag_gap": gap(big & (FE["any_flag"].to_numpy() == 1))}

# the ledger of the 135
lg = pd.DataFrame({"match_id": ids, "kickoff_utc": b.kickoff_utc.to_numpy(), "season": season,
                   "home": mi.loc[ids, "home_team"].to_numpy(), "away": mi.loc[ids, "away_team"].to_numpy(),
                   "score": [f"{int(mi.at[i, 'home_goals'])}-{int(mi.at[i, 'away_goals'])}" for i in ids], "result": b.result.to_numpy()})
for k, lab in (("V1x", "nolineup"), ("V2x", "xi"), ("PS", "pin_fri"), ("PSC", "pin_close")):
    for j, o in enumerate("hda"):
        lg[f"{lab}_{o}"] = P[k][:, j].round(4)
lg["move_max"] = move_max.round(4)
lg["move_to"] = np.array(["H", "D", "A"])[d_mkt.argmax(1)]
lg["moved_toward_tabet"] = toward
lg["ll_V2x_minus_close"] = d_all.round(4)
lg["ll_V2x_minus_friday"] = (L["V2x"] - L["PS"]).round(4)
for c in ["h_absent_regulars", "a_absent_regulars", "h_absent_importance", "a_absent_importance", "h_absent_top3",
          "a_absent_top3", "h_newcomer_importance", "a_newcomer_importance", "h_changes_vs_last", "a_changes_vs_last",
          "h_gk_change", "a_gk_change", "h_def_count_change", "a_def_count_change", "h_rest_days", "a_rest_days",
          "h_europe", "a_europe", "lineup_response", "any_flag"]:
    lg[c] = FE[c].to_numpy().round(4) if FE[c].dtype.kind == "f" else FE[c].to_numpy()
lg["verified_news"] = "not available: no timestamped pre-match news archive (API-Football injuries are post-match)"
lg["big_move"] = big
lg["quiet_control_for"] = ""
for i, j in pairs:
    lg.loc[j, "quiet_control_for"] = ids[i]
lg[big | lg.quiet_control_for.ne("").to_numpy()].to_csv(out_dir / "lm1_ledger.csv", index=False)

# ---------------------------------------------------------------- lineup response (attenuation) check, outcome-fitted
lr = np.log(P["V2x"]) - np.log(P["V1x"])


def scaled(k, mask=ALL):
    z = np.log(P["V1x"][mask]) + k * lr[mask]
    p = np.exp(z - z.max(1, keepdims=True))
    return p / p.sum(1, keepdims=True)


def nll_k(k, mask):
    p = scaled(k, mask)
    return -np.log(p[np.arange(mask.sum()), y[mask]]).mean()


att = {"in_sample_all": round(minimize_scalar(lambda k: nll_k(k, ALL), bounds=(0, 4), method="bounded").x, 3)}
wf_new = np.full(n, np.nan)
for t, se in enumerate(SEASONS[1:], 1):
    tr, te = np.isin(season, SEASONS[:t]), season == se
    k = minimize_scalar(lambda k: nll_k(k, tr), bounds=(0, 4), method="bounded").x
    att[f"fit_before_{se}"] = round(k, 3)
    p = scaled(k, te)
    wf_new[te] = -np.log(p[np.arange(te.sum()), y[te]])
ev = season != SEASONS[0]
L["V2x_k"] = np.where(ev, wf_new, L["V2x"])
att["walk_forward_gain_vs_V2x_2023_26"] = gap(ev, a="V2x_k", c="V2x")
att["big_moves_gain"] = gap(ev & big, a="V2x_k", c="V2x")
R["lineup_response_scale"] = att

# ---------------------------------------------------------------- DR1 diagnostics
lam = b[["lam_home", "lam_away"]].to_numpy(float)
G = np.arange(16)


def grid(lh, la, rho):
    M = np.outer(poisson.pmf(G, lh), poisson.pmf(G, la))
    M[0, 0] *= 1 - lh * la * rho
    M[0, 1] *= 1 + lh * rho
    M[1, 0] *= 1 + la * rho
    M[1, 1] *= 1 - rho
    return M / M.sum()


rho = np.zeros(n)
resid = np.zeros(n)
for i in range(n):
    lo_, hi_ = -0.3, 0.3
    for _ in range(50):
        md = (lo_ + hi_) / 2
        pdm = np.trace(grid(lam[i, 0], lam[i, 1], md))
        lo_, hi_ = (lo_, md) if pdm < P["V2x"][i, 1] else (md, hi_)   # draw probability falls as rho rises
    rho[i] = (lo_ + hi_) / 2
    gg = grid(lam[i, 0], lam[i, 1], rho[i])
    resid[i] = abs(np.tril(gg, -1).sum() - P["V2x"][i, 0])
dr = {"rho_backout_max_home_residual": round(float(resid.max()), 5), "rho_median": round(float(np.median(rho)), 4)}
pdv, pdm_ = P["V2x"][:, 1], P["PSC"][:, 1]
isd = (y == 1).astype(float)


def auc(s, t):
    from scipy.stats import rankdata
    rk = rankdata(s)
    n1 = t.sum()
    return float((rk[t == 1].sum() - n1 * (n1 + 1) / 2) / (n1 * (len(t) - n1)))


dr["mean_pred_draw"] = {"V2x": round(float(pdv.mean()), 4), "PSC": round(float(pdm_.mean()), 4), "observed": round(float(isd.mean()), 4)}
dr["sd_pred_draw"] = {"V2x": round(float(pdv.std()), 4), "PSC": round(float(pdm_.std()), 4)}
dr["draw_brier"] = {"V2x": round(float(((pdv - isd) ** 2).mean()), 5), "PSC": round(float(((pdm_ - isd) ** 2).mean()), 5)}
dr["draw_auc"] = {"V2x": round(auc(pdv, isd), 4), "PSC": round(auc(pdm_, isd), 4)}
dr["corr_V2x_PSC_draw"] = round(float(np.corrcoef(pdv, pdm_)[0, 1]), 3)
rel = []
for lo_, hi_ in [(0, .22), (.22, .25), (.25, .28), (.28, 1)]:
    k = (pdv >= lo_) & (pdv < hi_)
    rel.append({"V2x_bin": [lo_, hi_], "n": int(k.sum()), "pred": round(float(pdv[k].mean()), 4), "obs": round(float(isd[k].mean()), 4)})
dr["reliability_V2x"] = rel
relm = []
for lo_, hi_ in [(0, .22), (.22, .25), (.25, .28), (.28, 1)]:
    k = (pdm_ >= lo_) & (pdm_ < hi_)
    relm.append({"PSC_bin": [lo_, hi_], "n": int(k.sum()), "pred": round(float(pdm_[k].mean()), 4), "obs": round(float(isd[k].mean()), 4)})
dr["reliability_PSC"] = relm
T, D = lam.sum(1), np.abs(lam[:, 0] - lam[:, 1])
for name, x in (("by_total_goals", T), ("by_abs_goal_diff", D)):
    q = np.quantile(x, [1 / 3, 2 / 3])
    g = np.digitize(x, q)
    dr[name] = [{"tertile": i, "range": [round(float(x[g == i].min()), 3), round(float(x[g == i].max()), 3)], "n": int((g == i).sum()),
                 "V2x": round(float(pdv[g == i].mean()), 4), "PSC": round(float(pdm_[g == i].mean()), 4),
                 "obs": round(float(isd[g == i].mean()), 4), "gap": gap(g == i)["gap"]} for i in range(3)]
hg, ag = mi.loc[ids, "home_goals"].to_numpy(int), mi.loc[ids, "away_goals"].to_numpy(int)
sc = {}
for s in (0, 1, 2):
    pred = sum(grid(lam[i, 0], lam[i, 1], rho[i])[s, s] for i in range(n))
    sc[f"{s}-{s}"] = {"pred": round(float(pred), 1), "obs": int(((hg == s) & (ag == s)).sum())}
dr["scorelines"] = sc

# candidate: conditional draw multiplier, walk-forward by season, L2 0.1 on slopes (fixed, not tuned)
zt, zd = (T - T.mean()) / T.std(), (D - D.mean()) / D.std()
X = {"const": np.c_[np.ones(n)], "cond": np.c_[np.ones(n), zt, zd, zt * zd]}


def drp(w, Xm, base):
    e = np.exp(Xm @ w)
    q = base.copy()
    q[:, 1] *= e
    return q / q.sum(1, keepdims=True)


wf = {}
for name, Xf in X.items():
    newl = np.full(n, np.nan)
    ws = {}
    for t, se in enumerate(SEASONS[1:], 1):
        tr, te = np.isin(season, SEASONS[:t]), season == se

        def f(w):
            q = drp(w, Xf[tr], P["V2x"][tr])
            return -np.log(q[np.arange(tr.sum()), y[tr]]).mean() + 0.1 * (w[1:] ** 2).sum() / tr.sum()
        w = minimize(f, np.zeros(Xf.shape[1]), method="BFGS").x
        ws[se] = [round(v, 4) for v in w]
        q = drp(w, Xf[te], P["V2x"][te])
        newl[te] = -np.log(q[np.arange(te.sum()), y[te]])
    L[f"DR_{name}"] = np.where(ev, newl, L["V2x"])
    wf[name] = {"weights_by_eval_season": ws, "gain_vs_V2x_2023_26": gap(ev, a=f"DR_{name}", c="V2x"),
                "by_season": {se: gap(season == se, a=f"DR_{name}", c="V2x")["gap"] for se in SEASONS[1:]}}
dr["walk_forward_draw_multiplier"] = wf
R["dr1"] = dr

# ---------------------------------------------------------------- confounder checks on the movement finding
dis_fri = np.abs(P["V2x"] - P["PS"]).max(1)   # TaBet vs the Friday price (before any of the move)
gm = np.digitize(move_max, np.quantile(move_max, [0.5, 0.9]))
gd = np.digitize(dis_fri, np.quantile(dis_fri, [1 / 3, 2 / 3]))
conf = {"corr_move_vs_friday_disagreement": round(float(np.corrcoef(move_max, dis_fri)[0, 1]), 3),
        "move_within_disagreement_tertile": {f"disagree_t{t}": [gap((gd == t) & (gm == i))["gap"] for i in range(3)]
                                             for t in range(3)},
        "recent_2024_26_by_move": [gap(np.isin(season, ["2024-25", "2025-26"]) & (gm == i)) for i in range(3)],
        "early_2022_24_by_move": [gap(np.isin(season, ["2022-23", "2023-24"]) & (gm == i)) for i in range(3)]}
top3 = FE["absent_top3"].to_numpy(float) > 1
conf["move_within_absence_strata"] = {"top3_absent<=1": [gap(~top3 & (gm == i))["gap"] for i in range(3)],
                                      "top3_absent>=2": [gap(top3 & (gm == i))["gap"] for i in range(3)]}
R["confounders"] = conf

(out_dir / "results.json").write_text(json.dumps(R, indent=1, default=str))
print(json.dumps(R, indent=1, default=str))
