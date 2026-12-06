"""Paper betting from gameweek 12 of 2026-27: imaginary money, descriptive only (not a test, and nothing
here feeds a forecast). Written to site/data/paper-bets.json for the notebook.

The rule, fixed before gameweek 12 (user's choice, 2026-11-22):
  * every match with a logged record bets on TaBet's most likely result (pE, the predicted-lineup
    forecast; p0 if a record has no pE);
  * at Pinnacle's actual decimal price, margin included, in The Odds API snapshot matched to that record
    (the same snapshot as "Market at our forecast time"). No matched Pinnacle price: no bet;
  * the stake is 10% of the bankroll at the moment the record was logged, counting only bets settled by
    then (kickoff + 2 h). The bankroll starts at $100. Bets logged before any of them settle share the
    same base, so a full gameweek stakes about 10 x 10%.
Other staking rules (STRATEGIES; quarter Kelly is the user's choice of 2026-12-04) run on the same bets from
gameweek 12, each with its own $100 bankroll, written together to site/data/paper-bets-strategies.json.
Quarter Kelly:
  * for each result, edge = (our chance x price) - 1, from pE (p0 if no pE). Bet only on the result with the
    largest edge, and only if that edge is above 0; otherwise no bet;
  * the stake is a quarter of the Kelly fraction, 0.25 x edge / (price - 1), of the bankroll at the moment the
    record was logged (settled bets only), as in the first tracker.
  Chosen after a backtest of eight staking rules on 2022-26 (all lost money; quarter Kelly on the lineup
  model lost 2.2% per dollar staked), so its backtest number is flattered; the live record is the test.
Pinnacle's own prices live in the private odds bucket (amendment A8); this file publishes only the one
price each bet was struck at, by the user's decision of 2026-11-22.
"""
from __future__ import annotations

import gzip
import io
import json
from pathlib import Path

import pandas as pd

START, FRACTION, FIRST_GW = 100.0, 0.10, 12
KELLY = 0.25
SETTLE = pd.Timedelta(hours=2)
OUT = Path(__file__).resolve().parent.parent.parent / "site" / "data" / "paper-bets.json"
STRATEGIES_OUT_NAME = "paper-bets-strategies.json"
# every staking rule shown on the site, on the same bets: key -> (label, one-line description)
STRATEGIES = {
    "favourite": ("Back our favourite", "10% of the bankroll on the result we think is most likely, every match."),
    "kelly25": ("Quarter Kelly", "Bet only where our chance × the price is above 1, staking 0.25 × edge ÷ (price − 1)."),
    "kelly50": ("Half Kelly", "The same value bets, staking half the Kelly amount."),
    "kelly100": ("Full Kelly", "The same value bets, staking the full Kelly amount."),
    "value": ("Value, 10%", "10% on the result with the biggest positive edge; no edge, no bet."),
    "value5": ("Value, 5% edge", "10% on the biggest edge, but only when it is at least 5%."),
    "confident": ("Confident favourite", "10% on our favourite, only when we give it at least 50%."),
    "market": ("Market favourite", "10% on the bookmaker's favourite, every match: the yardstick."),
}
PICK = ("H", "D", "A")


def _private_get():
    from . import supabase_storage as ss
    from .odds_archive import RAW_BUCKET
    if not ss.configured():
        return None
    return lambda path: ss.get(RAW_BUCKET, path)


def pinnacle_price(fixture: int, retrieved: pd.Timestamp, get, cache: dict) -> list[float] | None:
    """Pinnacle's decimal odds (H, D, A) for one fixture in one private per-bookmaker snapshot."""
    stamp = pd.Timestamp(retrieved).strftime("%Y%m%dT%H%M%SZ")
    if stamp not in cache:
        try:
            cache[stamp] = pd.read_csv(io.BytesIO(gzip.decompress(get(f"oddsapi/books/{stamp}.csv.gz"))))
        except Exception:
            cache[stamp] = None
    b = cache[stamp]
    if b is None:
        return None
    row = b[(b["book"] == "pinnacle") & (pd.to_numeric(b["fpl_fixture"], errors="coerce") == fixture)]
    if row.empty:
        return None
    return [float(x) for x in row.iloc[0][["odds_h", "odds_d", "odds_a"]]]


def matched_snapshot(r: dict, odds_log: pd.DataFrame) -> pd.Timestamp | None:
    """The Odds API snapshot from the record's own run (as site_data's matched market), or None."""
    from .market_benchmark import select_snapshots
    from .odds_archive import API_SOURCE
    if odds_log is None or odds_log.empty:
        return None
    rec = pd.DataFrame([{k: r[k] for k in ("fpl_fixture", "logged_utc", "kickoff_utc")}])
    s = select_snapshots(rec, odds_log, source=API_SOURCE, with_last=False)
    if len(s) and not bool(s["later"].iloc[0]) and abs(float(s["hours_after_cutoff"].iloc[0])) <= 1.0:
        return pd.Timestamp(s["retrieved_utc"].iloc[0])
    return None


def build(logged: dict, odds_log: pd.DataFrame, results: dict, names: dict, get=None, out: Path = OUT) -> dict | None:
    """logged: fixture -> scoring record (site_data._logged). results: fixture -> "H"/"D"/"A" for
    finished matches. names: team id -> display name. get(path) reads the private bucket; without it,
    prices already in `out` are reused, and if a new bet would need one the file is left unchanged."""
    get = get if get is not None else _private_get()
    prev = {}
    if out.exists():
        prev = {b["fixture"]: b for b in json.loads(out.read_text()).get("bets", [])}
    cache: dict = {}
    bets = []
    for fx, r in logged.items():
        if (r.get("gameweek") or 0) < FIRST_GW:
            continue
        key = "pE" if "pE" in r["candidates"] else "p0"
        c = r["candidates"][key]
        p = [float(c["p_home"]), float(c["p_draw"]), float(c["p_away"])]
        i = max(range(3), key=lambda j: p[j])
        odds = (prev.get(fx) or {}).get("odds")
        if odds is None:
            snap = matched_snapshot(r, odds_log)
            if snap is not None:
                if get is None:
                    return None          # a price is needed and the private bucket is not reachable here
                odds = pinnacle_price(int(fx), snap, get, cache)
        bets.append({"fixture": int(fx), "gameweek": int(r["gameweek"]), "kickoff": r["kickoff_utc"],
                     "logged": r["logged_utc"], "home": names.get(r["home_id"], r["home_id"]),
                     "away": names.get(r["away_id"], r["away_id"]), "forecast": key, "pick": PICK[i],
                     "p_pick": round(p[i], 4), "p": [round(x, 4) for x in p], "odds": odds,
                     "result": results.get(int(fx))})
    st = strategies(bets)
    data = {"first_gameweek": FIRST_GW, **settle(bets)}
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(data, separators=(",", ":")) + "\n")
    (out.parent / STRATEGIES_OUT_NAME).write_text(json.dumps(st, separators=(",", ":")) + "\n")
    return data


def kelly_bet(b: dict, k: float = KELLY) -> dict:
    """Quarter-Kelly version of a tracker bet: the result with the largest positive edge, staked at
    k x edge / (price - 1) of the bankroll; no positive edge -> no bet (pick None)."""
    if b["odds"] is None:
        return b
    edge = [b["p"][j] * b["odds"][j] - 1 for j in range(3)]
    j = max(range(3), key=lambda x: edge[x])
    if edge[j] <= 0:
        return {**b, "pick": None, "p_pick": None, "edge": round(edge[j], 4), "stake_fraction": 0.0}
    return {**b, "pick": PICK[j], "p_pick": b["p"][j], "edge": round(edge[j], 4),
            "stake_fraction": round(k * edge[j] / (b["odds"][j] - 1), 5)}


def strategy_bet(b: dict, key: str) -> dict:
    """One tracker bet (with p and odds) under staking rule `key` (see STRATEGIES): sets pick and
    stake_fraction; pick None means no bet (skip says why)."""
    b = dict(b)
    if b["odds"] is None:
        return b
    p, o = b["p"], b["odds"]
    edge = [p[j] * o[j] - 1 for j in range(3)]
    if key.startswith("kelly"):
        return kelly_bet(b, int(key[5:]) / 100)
    if key in ("favourite", "confident"):
        j = max(range(3), key=lambda x: p[x])
        if key == "confident" and p[j] < 0.5:
            return {**b, "pick": None, "skip": "under 50%", "stake_fraction": 0.0}
    elif key == "market":
        j = min(range(3), key=lambda x: o[x])
    else:
        j = max(range(3), key=lambda x: edge[x])
        if edge[j] <= (0.05 if key == "value5" else 0.0):
            return {**b, "pick": None, "edge": round(edge[j], 4), "stake_fraction": 0.0}
    return {**b, "pick": PICK[j], "p_pick": p[j], "edge": round(edge[j], 4), "stake_fraction": FRACTION}


def strategies(bets: list[dict]) -> dict:
    """Every rule in STRATEGIES settled on the same bets, compactly: each match once, then per rule its
    summary and [fixture, pick, stake, pnl, status] rows in placement order."""
    keep = ("fixture", "gameweek", "kickoff", "logged", "home", "away", "p", "odds", "result")
    matches = [{k: b[k] for k in keep} for b in bets]
    out = {"first_gameweek": FIRST_GW, "start": START, "matches": matches, "strategies": []}
    for key, (label, rule) in STRATEGIES.items():
        s = settle([strategy_bet(m, key) for m in matches])
        rows = [[b["fixture"], b.get("pick"), b.get("stake"), b.get("pnl"), b.get("skip") or b["status"]] for b in s["bets"]]
        out["strategies"].append({"key": key, "label": label, "rule": rule,
                                  **{k: v for k, v in s.items() if k != "bets"}, "bets": rows})
    return out


def settle(bets: list[dict], start: float = START, fraction: float = FRACTION) -> dict:
    """The staking rule, shared by the live tracker and the backtest. Each bet needs logged (when it is
    placed), kickoff, pick, odds (H, D, A decimal, or None for no bet) and result (or None). Sorts the
    bets by placement and fills stake, pnl and status; returns the summary with the bets."""
    bets.sort(key=lambda b: (b["logged"], b["kickoff"], b.get("fixture", 0)))
    placed = [pd.Timestamp(b["logged"]) for b in bets]
    due_at = [pd.Timestamp(b["kickoff"]) + SETTLE for b in bets]
    blocked = False       # an earlier bet that should have settled has no result yet
    for k, b in enumerate(bets):
        if b["odds"] is None:
            b.update(status="no price", stake=None, pnl=None)
            continue
        if b.get("pick") is None:          # the rule passes on this match (no edge, or under 50%)
            b.update(status="no edge", stake=None, pnl=None)
            continue
        due = [x for j, x in enumerate(bets[:k]) if x["status"] in ("won", "lost", "pending") and due_at[j] <= placed[k]]
        if blocked or any(x["status"] == "pending" for x in due):
            b.update(status="pending", stake=None, pnl=None)
            blocked = True
            continue
        stake = round(b.get("stake_fraction", fraction) * (start + sum(x["pnl"] for x in due)), 2)
        b["stake"] = stake
        if b["result"] is None:
            b.update(status="pending", pnl=None)
            continue
        win = b["result"] == b["pick"]
        b.update(status="won" if win else "lost",
                 pnl=round(stake * (b["odds"][PICK.index(b["pick"])] - 1), 2) if win else -stake)
    done = [b for b in bets if b["status"] in ("won", "lost")]
    staked = sum(b["stake"] for b in done)
    pnl = sum(b["pnl"] for b in done)
    return {"start": start, "fraction": fraction, "bankroll": round(start + pnl, 2), "n_settled": len(done),
            "n_won": sum(b["status"] == "won" for b in done), "staked": round(staked, 2),
            "roi": round(pnl / staked, 4) if staked else None, "bets": bets}
