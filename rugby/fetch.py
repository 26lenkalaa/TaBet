"""Download international rugby data from API-Rugby (api-sports.io).

Only talks to the rugby API (v1.rugby.api-sports.io). The key comes from the RUGBY_API_KEY environment
variable, which the GitHub workflow fills from the repo secret of the same name. The key is never
printed or written to a file.

    python fetch.py probe     # about 15 requests: plan, competitions, which seasons the key can read, odds
    python fetch.py fetch     # at most BUDGET requests: new or changed games, plus odds for the coming week

`fetch` keeps everything in data/ (committed by the workflow): games.json (every international game
seen, one entry per game id), odds.jsonl (append-only: one line per game each time its odds are read)
and state.json (which competition-seasons are finished or blocked by the plan, so they aren't re-read).

The free plan allows 100 requests a day and 10 a minute, so calls are spaced 6.5 s apart and a run
stops early if fewer than 10 requests would be left for the day.
"""

import json
import os
import re
import sys
import time
from datetime import datetime, timedelta, timezone
from pathlib import Path
import urllib.error
import urllib.parse
import urllib.request

BASE = os.environ.get("RUGBY_API_BASE", "https://v1.rugby.api-sports.io")   # overridable for tests
PAUSE = float(os.environ.get("RUGBY_API_PAUSE", "6.5"))   # seconds between calls (10 a minute)
KEEP = 10   # requests always left unused for the day
BUDGET = int(os.environ.get("RUGBY_BUDGET", "60"))   # most requests one `fetch` run may use
DATA = Path(os.environ.get("RUGBY_DATA", Path(__file__).resolve().parent / "data"))
ODDS_DAYS = 7    # read odds for games starting within this many days
FINISHED = ("FT", "AET", "AP", "AW")   # final scores; AW = awarded

# Men's international XV competitions, as API-Rugby names them. Matched case-insensitively; sevens,
# women's and age-grade competitions are left out on purpose.
INTERNATIONAL = [
    "Six Nations", "Rugby Championship", "World Cup", "Friendly International", "Lions Tour",
    "Nations Cup", "Autumn Nations Cup", "Pacific Nations Cup", "Rugby Europe Championship",
    "Americas Championship", "Pacific Challenge", "Nations Championship",
]
SKIP_WORDS = ("women", "7's", "sevens", "u20", "u18", "u19", "trophy", "conference")


class Budget(Exception):
    """Raised when a call would eat into the requests we keep for the day."""


class Client:
    def __init__(self, key: str):
        self.key = key
        self.calls = 0
        self.remaining = None   # from the x-ratelimit-requests-remaining header
        self._last = 0.0

    def get(self, endpoint: str, **params) -> dict:
        if self.remaining is not None and self.remaining <= KEEP:
            raise Budget(f"only {self.remaining} requests left today; stopping to keep {KEEP} spare")
        wait = PAUSE - (time.monotonic() - self._last)
        if self._last and wait > 0:
            time.sleep(wait)
        url = BASE + "/" + endpoint + ("?" + urllib.parse.urlencode(params) if params else "")
        req = urllib.request.Request(url, headers={"x-apisports-key": self.key, "Accept": "application/json"})
        try:
            with urllib.request.urlopen(req, timeout=30) as resp:
                body = json.load(resp)
                left = resp.headers.get("x-ratelimit-requests-remaining")
        except urllib.error.HTTPError as error:
            raise RuntimeError(f"{endpoint}: HTTP {error.code}") from None
        finally:
            self._last = time.monotonic()
            self.calls += 1
        if left is not None and left.strip().lstrip("-").isdigit():
            self.remaining = int(left)
        return body


def errors_of(body: dict) -> str:
    """API-Sports puts problems in `errors`, as a list or a dict; turn either into one line."""
    errs = body.get("errors") or []
    if isinstance(errs, dict):
        return "; ".join(f"{k}: {v}" for k, v in errs.items())
    return "; ".join(str(e) for e in errs)


def is_international(name: str) -> bool:
    low = name.lower()
    if any(w in low for w in SKIP_WORDS):
        return False
    return any(low == want.lower() or low.startswith(want.lower()) for want in INTERNATIONAL)


def probe(client: Client) -> dict:
    report: dict = {"plan": None, "competitions": [], "season_access": [], "odds": None, "problems": []}

    # 1. the account: plan name and today's usage (no key or email in the report)
    status = client.get("status")
    acct = status.get("response") or {}
    if isinstance(acct, dict):
        sub = acct.get("subscription") or {}
        reqs = acct.get("requests") or {}
        report["plan"] = {"plan": sub.get("plan"), "active": sub.get("active"),
                          "used_today": reqs.get("current"), "limit_day": reqs.get("limit_day")}
    if errors_of(status):
        report["problems"].append("status: " + errors_of(status))

    # 2. every competition in one call; keep the men's international XV ones
    leagues = client.get("leagues")
    if errors_of(leagues):
        report["problems"].append("leagues: " + errors_of(leagues))
    comps = []
    rows = leagues.get("response") or []
    names = []
    for item in rows:
        # API-Rugby sends each league unwrapped ({id, name, country, seasons}); the docs' example wraps
        # it in "league". Accept both.
        lg = item.get("league") if isinstance(item.get("league"), dict) else item
        name = lg.get("name") or ""
        names.append(name)
        if not is_international(name):
            continue
        # a season is {"season": 2024, ...} or {"year": 2024, ...} depending on the API family
        years = sorted({int(y) for y in (s.get("season", s.get("year")) for s in item.get("seasons") or [] if isinstance(s, dict)) if str(y).isdigit()})
        comps.append({"id": lg.get("id"), "name": name, "country": (item.get("country") or {}).get("name"),
                      "seasons": f"{years[0]}-{years[-1]}" if years else "none", "n_seasons": len(years),
                      "_years": years})
    comps.sort(key=lambda c: c["name"])
    # what the list looked like, so a naming or shape mismatch shows up in the report
    report["leagues_returned"] = len(rows)
    report["international_looking_names"] = sorted({n for n in names if any(w in n.lower() for w in ("nation", "international", "world", "lions", "championship", "pacific", "americas"))})[:40]
    report["competitions"] = [{k: v for k, v in c.items() if k != "_years"} for c in comps]

    # 3. which seasons the key may read: try a spread of years on two busy competitions
    for want in ("Six Nations", "Friendly International"):
        comp = next((c for c in comps if c["name"].lower() == want.lower()), None)
        if not comp or not comp["_years"]:
            report["problems"].append(f"{want}: not found in the competition list")
            continue
        years = comp["_years"]
        tries = sorted({years[-1], years[-1] - 1, years[-1] - 2, years[-1] - 4, years[-1] - 8, years[0]} & set(years),
                       reverse=True)
        for year in tries:
            body = client.get("games", league=comp["id"], season=year)
            games = body.get("response") or []
            done = sum(1 for g in games if (g.get("status") or {}).get("short") in ("FT", "AET", "AP"))
            report["season_access"].append({"competition": want, "season": year, "games": len(games),
                                            "finished": done, "error": errors_of(body) or None})
            # 4. odds: once, on the first upcoming game we see
            if report["odds"] is None:
                upcoming = [g for g in games if (g.get("status") or {}).get("short") == "NS"]
                if upcoming:
                    g = upcoming[0]
                    odds = client.get("odds", game=g["id"])
                    books = []
                    for row in odds.get("response") or []:
                        books += [b.get("name") for b in row.get("bookmakers") or []]
                    report["odds"] = {"game": f'{g["teams"]["home"]["name"]} v {g["teams"]["away"]["name"]}',
                                      "date": g.get("date"), "bookmakers": len(books),
                                      "examples": books[:5], "error": errors_of(odds) or None}
    if report["odds"] is None:
        report["odds"] = "no upcoming game found in the seasons tried"
    report["requests_used_this_run"] = client.calls
    report["requests_left_today"] = client.remaining
    return report


# ---------------------------------------------------------------- fetch ----------------------------------

def unwrap(item: dict, key: str) -> dict:
    """API-Sports v1 sends some records flat and documents them wrapped; accept both."""
    return item.get(key) if isinstance(item.get(key), dict) else item


def season_years(item: dict) -> list[int]:
    return sorted({int(y) for y in (s.get("season", s.get("year")) for s in item.get("seasons") or [] if isinstance(s, dict)) if str(y).isdigit()})


def game_record(g: dict, comp: dict) -> dict | None:
    """One API game -> the fields the model uses. None if it isn't a usable game."""
    teams = g.get("teams") or {}
    home, away = (teams.get("home") or {}).get("name"), (teams.get("away") or {}).get("name")
    if not g.get("id") or not home or not away:
        return None
    scores = g.get("scores") or {}
    status = (g.get("status") or {}).get("short") or ""
    hs, as_ = scores.get("home"), scores.get("away")
    done = status in FINISHED and isinstance(hs, int) and isinstance(as_, int)
    return {"id": g["id"], "date": g.get("date"), "status": status, "league": comp["name"], "league_id": comp["id"],
            "season": comp.get("season"), "week": g.get("week"), "home": home, "away": away,
            "home_score": hs if done else None, "away_score": as_ if done else None,
            # World Cups are played at a host; everything else counts the home side as at home
            "neutral": "world cup" in comp["name"].lower()}


def market_from_odds(body: dict) -> dict:
    """Bookmaker odds for one game -> {bookmaker: {"H": odd, "D": odd, "A": odd}} from the match-result bet."""
    out = {}
    for row in body.get("response") or []:
        for bk in row.get("bookmakers") or []:
            for bet in bk.get("bets") or []:
                name = (bet.get("name") or "").lower()
                if not ("3way" in name.replace(" ", "") or name in ("home/away", "match winner", "1x2")):
                    continue
                prices = {}
                for v in bet.get("values") or []:
                    k = {"home": "H", "1": "H", "draw": "D", "x": "D", "away": "A", "2": "A"}.get(str(v.get("value", "")).strip().lower())
                    try:
                        odd = float(v.get("odd"))
                    except (TypeError, ValueError):
                        continue
                    if k and odd > 1:
                        prices[k] = odd
                if "H" in prices and "A" in prices:
                    # prefer the three-way market when a bookmaker has both
                    if bk.get("name") not in out or ("D" in prices and "D" not in out[bk.get("name")]):
                        out[bk.get("name") or str(bk.get("id"))] = prices
    return out


def load_json(path: Path, default):
    try:
        return json.loads(path.read_text())
    except (OSError, ValueError):
        return default


def fetch(client: Client, now: datetime | None = None) -> dict:
    now = now or datetime.now(timezone.utc)
    DATA.mkdir(parents=True, exist_ok=True)
    gpath, spath, opath = DATA / "games.json", DATA / "state.json", DATA / "odds.jsonl"
    games = {str(g["id"]): g for g in load_json(gpath, {"games": []}).get("games", [])}
    state = load_json(spath, {"done": [], "blocked": {}})
    done, blocked = set(state.get("done", [])), dict(state.get("blocked", {}))
    plan_range = state.get("plan_range")   # [first, last] season the plan allows, once the API has said so
    report = {"read": [], "skipped_blocked": 0, "skipped_plan": 0, "new_or_changed": 0, "odds_games": 0, "problems": []}

    def spend() -> bool:
        return client.calls < BUDGET

    leagues = client.get("leagues")
    if errors_of(leagues):
        report["problems"].append("leagues: " + errors_of(leagues))
    comps = []
    for item in leagues.get("response") or []:
        lg = unwrap(item, "league")
        if is_international(lg.get("name") or ""):
            comps.append({"id": lg.get("id"), "name": lg.get("name"), "years": season_years(item)})

    # newest seasons first, so the current season is always refreshed before older ones are filled in
    todo = []
    for c in comps:
        for y in c["years"]:
            key = f'{c["id"]}:{y}'
            if key in done:
                continue
            if plan_range and not (plan_range[0] <= y <= plan_range[1]):
                report["skipped_plan"] += 1   # outside the seasons the plan allows; don't spend a request
                continue
            if key in blocked and blocked[key] > (now - timedelta(days=30)).isoformat():
                report["skipped_blocked"] += 1   # the plan refused it recently; try again in a month
                continue
            todo.append((y, c, key))
    todo.sort(key=lambda t: -t[0])

    for year, comp, key in todo:
        if not spend():
            break
        if plan_range and not (plan_range[0] <= year <= plan_range[1]):
            report["skipped_plan"] += 1   # learned earlier in this same run
            continue
        body = client.get("games", league=comp["id"], season=year)
        err = errors_of(body)
        if err and not body.get("response"):
            blocked[key] = now.isoformat()
            m = re.search(r"from (\d{4}) to (\d{4})", err)
            if m:   # the free plan says which seasons it allows: stop asking for the others
                plan_range = [int(m.group(1)), int(m.group(2))]
            report["read"].append({"competition": comp["name"], "season": year, "games": 0, "blocked": err})
            continue
        rows = [game_record(g, dict(comp, season=year)) for g in body.get("response") or []]
        rows = [r for r in rows if r]
        for r in rows:
            old = games.get(str(r["id"]))
            if old != r:
                games[str(r["id"])] = r
                report["new_or_changed"] += 1
        report["read"].append({"competition": comp["name"], "season": year, "games": len(rows)})
        # a season is finished once all its games are and it ended over a week ago
        last = max((r["date"] or "" for r in rows), default="")
        if rows and all(r["home_score"] is not None or r["status"] in ("CANC", "PST", "ABD") for r in rows) and last < (now - timedelta(days=7)).isoformat():
            done.add(key)

    # odds for games in the next week, one request each, soonest first
    soon = sorted((g for g in games.values() if g["home_score"] is None and g["date"] and
                   now.isoformat() <= g["date"] <= (now + timedelta(days=ODDS_DAYS)).isoformat()), key=lambda g: g["date"])
    with opath.open("a") as fh:
        for g in soon:
            if not spend():
                break
            body = client.get("odds", game=g["id"])
            books = market_from_odds(body)
            if books:
                fh.write(json.dumps({"game": g["id"], "read_utc": now.strftime("%Y-%m-%dT%H:%M:%SZ"), "bookmakers": books}, sort_keys=True) + "\n")
                report["odds_games"] += 1

    gpath.write_text(json.dumps({"fetched_utc": now.strftime("%Y-%m-%dT%H:%M:%SZ"),
                                 "games": sorted(games.values(), key=lambda g: (g["date"] or "", g["id"]))}, indent=1, sort_keys=True) + "\n")
    spath.write_text(json.dumps({"done": sorted(done), "blocked": dict(sorted(blocked.items())), "plan_range": plan_range}, indent=1) + "\n")
    report["games_stored"] = len(games)
    report["requests_used_this_run"] = client.calls
    report["requests_left_today"] = client.remaining
    return report


def main() -> int:
    mode = sys.argv[1] if len(sys.argv) > 1 else "probe"
    key = os.environ.get("RUGBY_API_KEY", "").strip()
    if not key:
        print("RUGBY_API_KEY is not set. Add it under Settings > Secrets and variables > Actions.")
        return 1
    if mode not in ("probe", "fetch"):
        print(f"Unknown mode {mode!r}. Use probe or fetch.")
        return 2
    client = Client(key)
    try:
        report = probe(client) if mode == "probe" else fetch(client)
    except Budget as stop:
        report = {"stopped": str(stop), "requests_used_this_run": client.calls}
    except (RuntimeError, OSError, ValueError) as error:
        report = {"failed": str(error), "requests_used_this_run": client.calls}
    print(json.dumps(report, indent=2, ensure_ascii=False))
    return 0 if "failed" not in report else 1


if __name__ == "__main__":
    sys.exit(main())
