"""Replay every international game in date order, then write the website's rugby data.

    python build.py                     # data/ -> ../site/data/rugby.json
    python build.py --out somewhere.json

For each finished game, the forecast is made from ratings as they stood before it (a walk-forward
backtest: no game ever sees its own result), scored, and only then used to update the ratings.
Upcoming games are forecast from the final ratings.

The market: for each game, the last odds read before kickoff (data/odds.jsonl), each bookmaker's
prices turned into chances with its margin removed (proportionally), then the median across
bookmakers. A bookmaker that only prices home/away gets a 2% draw, so a draw doesn't score as
impossible. Odds are a benchmark only; they never go into the model.
"""

from __future__ import annotations

import argparse
import json
import random
import statistics
from datetime import datetime, timedelta, timezone
from pathlib import Path

from model import Model, Params, brier, log_loss, ncdf, result_index

HERE = Path(__file__).resolve().parent
DRAW_IF_TWO_WAY = 0.02


# "Friendly International" also holds games against invitational, second-string and club sides. They
# aren't tests between nations, so they're left out of the ratings and the page.
NOT_A_NATION = ("barbarian", "maori", "invitational", "select", "emerging", "development", "president")
CLUBS = {"munster", "leinster", "ulster", "connacht", "glasgow warriors", "edinburgh", "ospreys", "cardiff", "scarlets", "dragons",
         "bristol", "harlequins", "saracens", "leicester tigers", "northampton saints", "toulouse", "racing 92", "stade francais"}


def is_nation(name: str) -> bool:
    low = (name or "").strip().lower()
    if not low or low in CLUBS or any(w in low for w in NOT_A_NATION):
        return False
    return not low.endswith((" a", " b", " xv", " u20", " u18", " 7s", " sevens"))


def _read_games(path: Path) -> list[dict]:
    try:
        games = json.loads(path.read_text()).get("games", [])
    except (OSError, ValueError):
        return []
    return [g for g in games if is_nation(g.get("home")) and is_nation(g.get("away"))]


MIN_WR_RESULTS = 100   # below this, World Rugby's file is treated as missing or broken


def load_source(data: Path) -> tuple[list[dict], str]:
    """World Rugby's results and fixtures (worldrugby.py) when they're there and look healthy,
    otherwise API-Rugby's (fetch.py: free plan, 2022 to 2024)."""
    wr = _read_games(data / "worldrugby_games.json")
    if sum(1 for g in wr if g.get("home_score") is not None) >= MIN_WR_RESULTS:
        return wr, "World Rugby"
    return _read_games(data / "games.json"), "API-Rugby (free plan, 2022 to 2024)"


def load_games(data: Path) -> list[dict]:
    return load_source(data)[0]


def load_official(data: Path) -> dict:
    """World Rugby's official men's rankings by team name, if worldrugby.py has read them."""
    try:
        rows = json.loads((data / "worldrugby_rankings.json").read_text()).get("rankings", [])
    except (OSError, ValueError):
        return {}
    return {r["team"]: {"position": r.get("position"), "points": r.get("points")} for r in rows if r.get("team")}


def load_odds(data: Path) -> dict:
    """game id -> list of (read_utc, {bookmaker: {"H","D","A"}}), oldest first."""
    out: dict = {}
    try:
        lines = (data / "odds.jsonl").read_text().splitlines()
    except OSError:
        return out
    for line in lines:
        try:
            row = json.loads(line)
        except ValueError:
            continue
        out.setdefault(str(row.get("game")), []).append((row.get("read_utc") or "", row.get("bookmakers") or {}))
    for v in out.values():
        v.sort(key=lambda r: r[0])
    return out


def book_probs(prices: dict) -> list[float] | None:
    try:
        inv = [1 / prices["H"], (1 / prices["D"]) if "D" in prices else None, 1 / prices["A"]]
    except (KeyError, ZeroDivisionError, TypeError):
        return None
    if inv[1] is None:
        s = inv[0] + inv[2]
        return [inv[0] / s * (1 - DRAW_IF_TWO_WAY), DRAW_IF_TWO_WAY, inv[2] / s * (1 - DRAW_IF_TWO_WAY)]
    s = sum(inv)
    return [x / s for x in inv]


def market(odds_rows: list, kickoff: str | None) -> dict | None:
    """The last odds read before kickoff, as one set of chances (median across bookmakers)."""
    rows = [r for r in odds_rows if not kickoff or r[0] <= kickoff]
    if not rows:
        return None
    read, books = rows[-1]
    probs = [p for p in (book_probs(b) for b in books.values()) if p]
    if not probs:
        return None
    med = [statistics.median(p[k] for p in probs) for k in range(3)]
    s = sum(med)
    return {"p": [round(x / s, 4) for x in med], "bookmakers": len(probs), "read_utc": read}


def rnd(p: list) -> list:
    return [round(x, 4) for x in p]


# margin bands for a preview: home by 15+, 8-14, 1-7, draw, away 1-7, 8-14, 15+
BANDS = [("home", 15, None), ("home", 8, 14), ("home", 1, 7), ("draw", 0, 0), ("away", 1, 7), ("away", 8, 14), ("away", 15, None)]


def margin_bands(margin: float, sigma: float) -> list[float]:
    """Chance of each band of the home side's winning margin, from Normal(margin, sigma)."""
    def between(lo, hi):   # P(lo - 0.5 < X < hi + 0.5), with None meaning no limit
        a = 0.0 if lo is None else ncdf((lo - 0.5 - margin) / sigma)
        b = 1.0 if hi is None else ncdf((hi + 0.5 - margin) / sigma)
        return max(0.0, b - a)
    out = []
    for side, lo, hi in BANDS:
        if side == "draw":
            out.append(between(0, 0))
        elif side == "home":
            out.append(between(lo, hi))
        else:
            out.append(between(None if hi is None else -hi, -lo))
    s = sum(out)
    return [round(x / s, 4) for x in out]


def side_result(g: dict, team: str) -> dict:
    """One finished game from one side's point of view."""
    home = g["home"] == team
    f, a = (g["home_score"], g["away_score"]) if home else (g["away_score"], g["home_score"])
    return {"date": g["date"][:10], "opponent": g["away"] if home else g["home"], "home": home, "for": f, "against": a,
            "result": "W" if f > a else ("D" if f == a else "L"), "league": g.get("league")}


def tournament(group: list[dict], finished: list[dict], model: Model, sims: int = 10000, seed: int = 7) -> list[dict]:
    """Simulate a competition's remaining games: 4 points a win, 2 a draw, 1 for losing by 7 or less.
    (Try bonus points need try counts, which the data doesn't have, so they're left out.)"""
    rng = random.Random(seed)
    teams = sorted({t for g in group + finished for t in (g["home"], g["away"])})
    base = {t: 0 for t in teams}
    def award(pts, h, a, hs, as_):
        if hs > as_: pts[h] += 4; pts[a] += 1 if hs - as_ <= 7 else 0
        elif hs < as_: pts[a] += 4; pts[h] += 1 if as_ - hs <= 7 else 0
        else: pts[h] += 2; pts[a] += 2
    for g in finished:
        award(base, g["home"], g["away"], g["home_score"], g["away_score"])
    exp = [(g["home"], g["away"], model.expected_margin(g["home"], g["away"], g.get("neutral", False))) for g in group]
    first = {t: 0 for t in teams}; total = {t: 0.0 for t in teams}
    for _ in range(sims):
        pts = dict(base)
        for h, a, m in exp:
            d = round(rng.gauss(m, model.p.sigma))
            award(pts, h, a, max(d, 0) + 10, max(-d, 0) + 10)
        top = max(pts.values())
        winners = [t for t in teams if pts[t] == top]
        for t in winners: first[t] += 1 / len(winners)
        for t in teams: total[t] += pts[t]
    rows = [{"team": t, "points_now": base[t], "expected_points": round(total[t] / sims, 1), "win": round(first[t] / sims, 4)} for t in teams]
    return sorted(rows, key=lambda r: (-r["win"], -r["expected_points"]))


def build(games: list[dict], odds: dict, params: Params | None = None, now: datetime | None = None,
          source: str = "API-Rugby", official: dict | None = None) -> dict:
    now = now or datetime.now(timezone.utc)
    stamp = now.strftime("%Y-%m-%dT%H:%M:%SZ")
    model = Model(params or Params())
    done = sorted((g for g in games if g.get("home_score") is not None and g.get("away_score") is not None and g.get("date")),
                  key=lambda g: (g["date"], g["id"]))
    upcoming = sorted((g for g in games if g.get("home_score") is None and g.get("date") and g["date"] >= stamp
                       and g.get("status") not in ("CANC", "PST", "ABD")), key=lambda g: (g["date"], g["id"]))

    played, ll, br, hits, merr, serr = [], [], [], [], [], []
    vs = {"n": 0, "ours": 0.0, "market": 0.0, "closer": 0}
    history: dict = {}      # team -> [(date, rating after the game)]
    scored_rows = []        # (game, forecast, result index) for the reliability tables
    for g in done:
        f = model.forecast(g["home"], g["away"], g.get("neutral", False), g["date"])
        hs, as_ = g["home_score"], g["away_score"]
        i = result_index(hs, as_)
        mk = market(odds.get(str(g["id"]), []), g["date"])
        rec = {"id": g["id"], "date": g["date"], "league": g.get("league"), "home": g["home"], "away": g["away"],
               "neutral": g.get("neutral", False), "score": [hs, as_], "p": rnd(f["p"]), "pred_score": f["score"],
               "margin": round(f["margin"], 1), "market": mk}
        # the first few games of a team's history are forecasts from nothing; score only rated sides
        rated = model.played.get(g["home"], 0) >= 3 and model.played.get(g["away"], 0) >= 3
        rec["scored"] = rated
        if rated:
            ll.append(log_loss(f["p"], i)); br.append(brier(f["p"], i))
            hits.append(max(range(3), key=lambda k: f["p"][k]) == i)
            merr.append(abs((hs - as_) - f["margin"]))
            serr.append((abs(hs - f["score"][0]) + abs(as_ - f["score"][1])) / 2)
            if mk:
                vs["n"] += 1; vs["ours"] += log_loss(f["p"], i); vs["market"] += log_loss(mk["p"], i)
                vs["closer"] += f["p"][i] > mk["p"][i]
            scored_rows.append((g, f, i))
        played.append(rec)
        model.update(g["home"], g["away"], hs, as_, g.get("neutral", False), g["date"])
        for t in (g["home"], g["away"]):
            history.setdefault(t, []).append((g["date"], model.r(t)))

    def h2h(a: str, b: str) -> dict:
        meet = [x for x in done if {x["home"], x["away"]} == {a, b}][-5:][::-1]
        rows = [side_result(x, a) for x in meet]
        return {"games": rows, "wins": sum(r["result"] == "W" for r in rows), "draws": sum(r["result"] == "D" for r in rows),
                "losses": sum(r["result"] == "L" for r in rows),
                "avg_margin": round(sum(r["for"] - r["against"] for r in rows) / len(rows), 1) if rows else None}

    ahead = []
    for g in upcoming:
        f = model.forecast(g["home"], g["away"], g.get("neutral", False), g["date"])
        ahead.append({"id": g["id"], "date": g["date"], "league": g.get("league"), "season": g.get("season"), "home": g["home"], "away": g["away"],
                      "neutral": g.get("neutral", False), "p": rnd(f["p"]), "pred_score": f["score"],
                      "margin": round(f["margin"], 1), "total": round(f["total"], 1), "bands": margin_bands(f["margin"], model.p.sigma),
                      "h2h": h2h(g["home"], g["away"]), "market": market(odds.get(str(g["id"]), []), None)})

    n = len(ll)
    summary = {"games": len(done), "scored": n,
               "log_loss": round(sum(ll) / n, 4) if n else None, "brier": round(sum(br) / n, 4) if n else None,
               "winner_right": round(sum(hits) / n, 4) if n else None,
               "margin_error": round(sum(merr) / n, 1) if n else None, "score_error": round(sum(serr) / n, 1) if n else None,
               "first": done[0]["date"][:10] if done else None, "last": done[-1]["date"][:10] if done else None,
               "vs_market": {"games": vs["n"], "ours": round(vs["ours"] / vs["n"], 4) if vs["n"] else None,
                             "market": round(vs["market"] / vs["n"], 4) if vs["n"] else None, "closer": vs["closer"]}}
    # ---- teams: rating, rank, a year's change, form, record, points ----
    last_date = done[-1]["date"] if done else stamp
    year_ago = (datetime.fromisoformat(last_date.replace("Z", "+00:00")) - timedelta(days=365)).isoformat()
    teams = []
    for t, r in model.rating.items():
        games_t = [x for x in done if t in (x["home"], x["away"])]
        if len(games_t) < 5:
            continue
        before = [v for d, v in history.get(t, []) if d <= year_ago]
        recent_rows = [side_result(x, t) for x in games_t[-10:]]
        last12 = [side_result(x, t) for x in games_t if x["date"] > year_ago]
        homes = [side_result(x, t) for x in games_t if x["home"] == t and not x.get("neutral")]
        teams.append({"team": t, "rating": round(r, 1), "games": len(games_t),
                      "change_year": round(r - before[-1], 1) if before else None,
                      "form": [{k: v for k, v in x.items() if k != "league"} for x in recent_rows[-5:][::-1]],
                      "record_year": {k: sum(x["result"] == k for x in last12) for k in "WDL"},
                      "points_for": round(sum(x["for"] for x in recent_rows) / len(recent_rows), 1),
                      "points_against": round(sum(x["against"] for x in recent_rows) / len(recent_rows), 1),
                      "home_win": round(sum(x["result"] == "W" for x in homes) / len(homes), 3) if homes else None})
    teams.sort(key=lambda x: -x["rating"])
    official = official or {}
    for k, x in enumerate(teams):
        x["rank"] = k + 1
        o = official.get(x["team"])
        x["official_rank"] = o["position"] if o else None
        x["official_points"] = round(o["points"], 2) if o and isinstance(o.get("points"), (int, float)) else None
    rank = {x["team"]: x for x in teams}
    for g in ahead:
        g["teams"] = {side: ({k: rank[g[side]][k] for k in ("rating", "rank", "official_rank", "form", "record_year", "points_for", "points_against", "change_year")}
                             if g[side] in rank else None) for side in ("home", "away")}

    # ---- how reliable: calibration, by competition, by year, biggest misses ----
    bins = []
    for lo in (0.4, 0.5, 0.6, 0.7, 0.8, 0.9):
        rows = [(f, i) for _, f, i in scored_rows if lo <= max(f["p"]) < lo + 0.1 or (lo == 0.9 and max(f["p"]) >= 1.0)]
        if rows:
            bins.append({"from": lo, "to": round(lo + 0.1, 1), "games": len(rows),
                         "said": round(sum(max(f["p"]) for f, _ in rows) / len(rows), 3),
                         "happened": round(sum(f["p"].index(max(f["p"])) == i for f, i in rows) / len(rows), 3)})
    def group_stats(key):
        out = {}
        for g, f, i in scored_rows:
            out.setdefault(key(g), []).append((f, i))
        return sorted(({"name": k, "games": len(v), "winner_right": round(sum(f["p"].index(max(f["p"])) == i for f, i in v) / len(v), 3),
                        "log_loss": round(sum(log_loss(f["p"], i) for f, i in v) / len(v), 3)} for k, v in out.items() if k),
                      key=lambda x: -x["games"])
    misses = sorted(scored_rows, key=lambda r: r[1]["p"][r[2]])[:5]
    reliability = {"calibration": bins, "by_competition": group_stats(lambda g: g.get("league")),
                   "by_year": sorted(group_stats(lambda g: g["date"][:4]), key=lambda x: x["name"]),
                   "misses": [{"date": g["date"][:10], "league": g.get("league"), "home": g["home"], "away": g["away"],
                               "score": [g["home_score"], g["away_score"]], "chance": round(f["p"][i], 3),
                               "pred_score": f["score"]} for g, f, i in misses]}

    # ---- rugby by the numbers ----
    at_home = [g for g in done if not g.get("neutral")]
    facts = {"games": len(done),
             "home_win": round(sum(g["home_score"] > g["away_score"] for g in at_home) / len(at_home), 3) if at_home else None,
             "draws": round(sum(g["home_score"] == g["away_score"] for g in done) / len(done), 3) if done else None,
             "avg_total": round(sum(g["home_score"] + g["away_score"] for g in done) / len(done), 1) if done else None,
             "avg_margin": round(sum(abs(g["home_score"] - g["away_score"]) for g in done) / len(done), 1) if done else None,
             "home_edge": round(sum(g["home_score"] - g["away_score"] for g in at_home) / len(at_home), 1) if at_home else None,
             "close": round(sum(abs(g["home_score"] - g["away_score"]) <= 7 for g in done) / len(done), 3) if done else None}

    # ---- tournaments still to be played (four or more games left in one competition-season) ----
    groups: dict = {}
    for g in upcoming:
        groups.setdefault((g.get("league"), g.get("season")), []).append(g)
    tournaments = []
    for (lg, season), grp in groups.items():
        if not lg or len(grp) < 4 or "friendly" in lg.lower():
            continue
        fin = [g for g in done if g.get("league") == lg and g.get("season") == season]
        tournaments.append({"league": lg, "season": season, "games_left": len(grp), "games_played": len(fin), "table": tournament(grp, fin, model)})

    # ---- plain-words insights ----
    insights = []
    soon = [g for g in ahead if g["date"] <= (now + timedelta(days=45)).isoformat()] or ahead[:10]
    if soon:
        fav = max(soon, key=lambda g: max(g["p"][0], g["p"][2]))
        side = "home" if fav["p"][0] >= fav["p"][2] else "away"
        insights.append({"kind": "favourite", "game": fav["id"], "text": f'Biggest favourite coming up: {fav[side]}, {round(max(fav["p"][0], fav["p"][2]) * 100)}% against {fav["away" if side == "home" else "home"]}.'})
        close = min(soon, key=lambda g: abs(g["margin"]))
        insights.append({"kind": "closest", "game": close["id"], "text": f'Closest game coming up: {close["home"]} v {close["away"]}, with an expected margin of {max(1, round(abs(close["margin"])))} point{"s" if round(abs(close["margin"])) != 1 else ""}.'})
        with_mk = [g for g in soon if g["market"]]
        if with_mk:
            def gap(g): return max(abs(g["p"][k] - g["market"]["p"][k]) for k in range(3))
            far = max(with_mk, key=gap)
            k = max(range(3), key=lambda k: abs(far["p"][k] - far["market"]["p"][k]))
            who = [far["home"], "a draw", far["away"]][k]
            insights.append({"kind": "market", "game": far["id"], "text": f'Where we disagree most with the betting market: {far["home"]} v {far["away"]}. We give {who} {round(far["p"][k] * 100)}%, the market {round(far["market"]["p"][k] * 100)}%.'})
    moved = [t for t in teams if t["change_year"] is not None]
    if moved:
        up, down = max(moved, key=lambda t: t["change_year"]), min(moved, key=lambda t: t["change_year"])
        if up["change_year"] > 0:
            insights.append({"kind": "riser", "text": f'Biggest riser over the past year: {up["team"]}, up {up["change_year"]} points to number {up["rank"]}.'})
        if down["change_year"] < 0:
            insights.append({"kind": "faller", "text": f'Biggest faller over the past year: {down["team"]}, down {abs(down["change_year"])} points to number {down["rank"]}.'})
    if teams:
        top = teams[0]
        insights.append({"kind": "strongest", "text": f'Strongest side in our data: {top["team"]}, rated {top["rating"]:+.1f} points against an average international team.'})
    recent_upsets = [(g, f, i) for g, f, i in scored_rows if g["date"] > year_ago]
    if recent_upsets:
        g, f, i = min(recent_upsets, key=lambda r: r[1]["p"][r[2]])
        winner = g["home"] if g["home_score"] > g["away_score"] else g["away"]
        if g["home_score"] != g["away_score"] and f["p"][i] < 0.35:
            insights.append({"kind": "upset", "text": f'Biggest upset in the latest year: {winner} beat {g["away"] if winner == g["home"] else g["home"]} {max(g["home_score"], g["away_score"])}–{min(g["home_score"], g["away_score"])} ({g["date"][:10]}), a result we gave {round(f["p"][i] * 100)}%.'})
    if tournaments:
        t0 = tournaments[0]; lead = t0["table"][0]
        insights.append({"kind": "tournament", "text": f'{t0["league"]} {t0["season"]}: {lead["team"]} win it in {round(lead["win"] * 100)}% of 10,000 simulations.'})

    # ---- for the match predictor: any two teams, from the ratings as they stand after the last result ----
    matchup = {"ratings_as_of": done[-1]["date"][:10] if done else None, "avg_total": round(model.avg_total(), 2),
               "home": model.p.home, "sigma": model.p.sigma, "form": model.p.form,
               "teams": {t: {"r": round(model.r(t), 3), "n": model.played.get(t, 0), "recent": model.recent.get(t, [])[-model.p.form:]}
                         for t in model.rating if model.played.get(t, 0) >= 5}}
    games_compact = [[g["date"][:10], g.get("league"), g["home"], g["away"], g["home_score"], g["away_score"]] for g in done]

    p = model.p
    return {"as_of": stamp, "source": source, "has_official": bool(official), "matchup": matchup, "games": games_compact, "model": {"k": p.k, "home": p.home, "sigma": p.sigma, "cap": p.cap, "new_season": p.new_season},
            "summary": summary, "insights": insights, "upcoming": ahead[:60], "recent": played[-60:][::-1],
            "teams": teams[:40], "ratings": [{"team": t["team"], "rating": t["rating"], "games": t["games"]} for t in teams[:30]],
            "reliability": reliability, "facts": facts, "tournaments": tournaments}


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--data", default=str(HERE / "data"))
    ap.add_argument("--out", default=str(HERE.parent / "site" / "data" / "rugby.json"))
    a = ap.parse_args()
    data = Path(a.data)
    games, source = load_source(data)
    out = build(games, load_odds(data), source=source, official=load_official(data))
    Path(a.out).parent.mkdir(parents=True, exist_ok=True)
    Path(a.out).write_text(json.dumps(out, indent=1) + "\n")
    s = out["summary"]
    print(f"Source: {source}. {s['games']} finished games ({s['scored']} scored), {len(out['upcoming'])} upcoming -> {a.out}")
    if s["scored"]:
        print(f"log-loss {s['log_loss']}, winner right {s['winner_right']:.0%}, margin off by {s['margin_error']} points on average")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
