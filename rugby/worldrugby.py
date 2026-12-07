"""Men's international rugby from World Rugby, the sport's governing body.

    python worldrugby.py          # results and fixtures, 2022 to the end of next year, plus the rankings

Reads the public feed behind world.rugby's own fixtures and results pages
(api.wr-rims-prod.pulselive.com/rugby/v3). It is not an advertised API, so this uses it lightly, with
the course liaison's agreement: about one request every 2 seconds, once a day, and finished years are
read once and then remembered. Credit on the site: "Results and rankings: World Rugby".

Writes, next to fetch.py's API-Rugby files:
  data/worldrugby_games.json    every men's test between two ranked nations, in the same shape as
                                games.json (results with scores, and upcoming fixtures)
  data/worldrugby_rankings.json the official men's world rankings (team, position, points)
  data/worldrugby_state.json    years already complete, so they aren't read again
  data/worldrugby_rankings_history.json
                                the official rankings as they stood on 1 January of each year, so the
                                backtest anchors each game to rankings from before it (read once each)

Only matches where both sides are in World Rugby's men's rankings are kept: that drops club, "A",
invitational and sevens sides without a hand-made list. If the rankings can't be read, build.py's
name check is used instead.
"""

from __future__ import annotations

import json
import os
import re
import sys
import time
import urllib.error
import urllib.parse
import urllib.request
from datetime import datetime, timezone
from pathlib import Path

BASE = os.environ.get("WR_API_BASE", "https://api.wr-rims-prod.pulselive.com/rugby/v3")
PAUSE = float(os.environ.get("WR_PAUSE", "2"))
DATA = Path(os.environ.get("RUGBY_DATA", Path(__file__).resolve().parent / "data"))
FIRST_YEAR = 2022
PAGE_SIZE = 100
AGENT = "TaBet student project (Northeastern SWE Fall 2026; github.com/26lenkalaa/TaBet)"

FINISHED = {"C", "CC", "F", "FT", "COMPLETE", "COMPLETED", "RESULT"}
NOT_PLAYED = {"X", "P", "PP", "PST", "POSTPONED", "CANC", "CANCELLED", "CANCELED", "A", "ABD", "ABANDONED"}


class Client:
    def __init__(self):
        self.calls = 0
        self._last = 0.0

    def get(self, path: str, **params) -> dict:
        wait = PAUSE - (time.monotonic() - self._last)
        if self._last and wait > 0:
            time.sleep(wait)
        url = BASE + path + ("?" + urllib.parse.urlencode(params) if params else "")
        req = urllib.request.Request(url, headers={"User-Agent": AGENT, "Accept": "application/json"})
        try:
            with urllib.request.urlopen(req, timeout=30) as resp:
                return json.load(resp)
        except urllib.error.HTTPError as error:
            raise RuntimeError(f"{path}: HTTP {error.code}") from None
        finally:
            self._last = time.monotonic()
            self.calls += 1


# ------------------------------------------------------------------ parsing ---------------------------
# The feed isn't documented, so each field is looked for under the names other public projects report,
# and anything unexpected is counted rather than guessed at.

def first(d: dict, *keys, default=None):
    for k in keys:
        if isinstance(d, dict) and d.get(k) not in (None, ""):
            return d[k]
    return default


def iso_time(m: dict) -> str | None:
    t = m.get("time")
    if isinstance(t, dict):
        ms = first(t, "millis", "epochMillis")
        if isinstance(ms, (int, float)):
            return datetime.fromtimestamp(ms / 1000, timezone.utc).strftime("%Y-%m-%dT%H:%M:%S+00:00")
        label = first(t, "label", "date")
        if isinstance(label, str) and re.match(r"\d{4}-\d{2}-\d{2}", label):
            return label[:10] + "T12:00:00+00:00"
    ms = first(m, "millis", "startTime")
    if isinstance(ms, (int, float)):
        return datetime.fromtimestamp(ms / 1000, timezone.utc).strftime("%Y-%m-%dT%H:%M:%S+00:00")
    if isinstance(ms, str) and re.match(r"\d{4}-\d{2}-\d{2}", ms):
        return ms[:19] + ("+00:00" if len(ms) <= 19 else "")
    return None


def competition(m: dict) -> str:
    events = m.get("events")
    label = None
    if isinstance(events, list) and events:
        label = first(events[0], "label", "name")
    label = label or first(m, "competition", "eventLabel") or "International"
    if isinstance(label, dict):
        label = first(label, "label", "name") or "International"
    # "Six Nations 2027" and "Autumn Nations Series 2025" -> the competition, without the year
    return re.sub(r"\s*\(?\b(19|20)\d{2}(/\d{2,4})?\)?\s*$", "", str(label)).strip() or "International"


def parse_match(m: dict, now_iso: str, nations: set | None = None) -> tuple[dict | None, str]:
    """One feed match -> a games.json record, or (None, why it was skipped)."""
    mid = first(m, "matchId", "id")
    teams = m.get("teams")
    if mid is None or not isinstance(teams, list) or len(teams) != 2:
        return None, "no id or not two teams"
    names = [first(t, "name", "title") for t in teams]
    ids = [first(t, "id", "teamId") for t in teams]
    if not all(names):
        return None, "team without a name"
    date = iso_time(m)
    if not date:
        return None, "no date"
    status = str(first(m, "status", "matchStatus", default="")).upper()
    scores = m.get("scores")
    if not (isinstance(scores, list) and len(scores) == 2):
        scores = [first(teams[0], "score"), first(teams[1], "score")]
    has_scores = all(isinstance(s, int) for s in scores)
    if status in NOT_PLAYED:
        state = "CANC"
    elif status in FINISHED or (has_scores and date < now_iso and not status.startswith("U") and not status.startswith("L")):
        state = "FT" if has_scores else "CANC"
    elif date >= now_iso or status.startswith("U"):
        state = "NS"
    else:
        state = "NS" if not has_scores else "FT"
    league = competition(m)
    venue = m.get("venue") if isinstance(m.get("venue"), dict) else {}
    venue_country = first(venue, "country")
    # neutral: a World Cup, or a third ranked nation hosting (country names like "United Kingdom" never count)
    neutral = "world cup" in league.lower() or bool(nations and venue_country in nations and venue_country not in names)
    done = state == "FT"
    return {"id": f"wr-{mid}", "date": date, "status": state, "league": league, "league_id": None,
            "season": int(date[:4]), "week": first(m, "eventPhase", "phase"), "home": names[0], "away": names[1],
            "home_score": scores[0] if done else None, "away_score": scores[1] if done else None, "neutral": neutral,
            "home_wr_id": ids[0], "away_wr_id": ids[1], "venue": first(venue, "name"), "venue_country": venue_country,
            "source": "worldrugby"}, ""


def effective_date(body: dict) -> str | None:
    """The date a rankings response says it's for (World Rugby snaps to its nearest update)."""
    eff = body.get("effective")
    if isinstance(eff, dict):
        label = first(eff, "label")
        if isinstance(label, str) and re.match(r"\d{4}-\d{2}-\d{2}", label):
            return label[:10]
        ms = first(eff, "millis")
        if isinstance(ms, (int, float)):
            return datetime.fromtimestamp(ms / 1000, timezone.utc).strftime("%Y-%m-%d")
    return None


def parse_rankings(body: dict) -> list[dict]:
    rows = first(body, "entries", "rankings", "content", default=[]) or []
    out = []
    for e in rows:
        team = e.get("team") if isinstance(e.get("team"), dict) else e
        name, tid = first(team, "name", "title"), first(team, "id", "teamId")
        if name:
            out.append({"team": name, "id": tid, "abbreviation": first(team, "abbreviation", "abbr"),
                        "position": first(e, "pos", "position", "rank"), "points": first(e, "pts", "points")})
    return out


# ------------------------------------------------------------------ download --------------------------

def load(path: Path, default):
    try:
        return json.loads(path.read_text())
    except (OSError, ValueError):
        return default


def run(client: Client, now: datetime | None = None) -> dict:
    now = now or datetime.now(timezone.utc)
    now_iso = now.strftime("%Y-%m-%dT%H:%M:%S+00:00")
    DATA.mkdir(parents=True, exist_ok=True)
    gpath, rpath, spath = DATA / "worldrugby_games.json", DATA / "worldrugby_rankings.json", DATA / "worldrugby_state.json"
    state = load(spath, {"complete_years": []})
    complete = set(state.get("complete_years", []))
    games = {g["id"]: g for g in load(gpath, {"games": []}).get("games", [])}
    report = {"years": [], "skipped": {}, "rankings": 0, "problems": [], "sample": None}

    # 1. the official rankings: which teams are nations, and their official position
    ranked_ids, ranked_names = set(), set()
    try:
        ranks = parse_rankings(client.get("/rankings/mru"))
        if ranks:
            rpath.write_text(json.dumps({"read_utc": now_iso[:19] + "Z", "rankings": ranks}, indent=1) + "\n")
            ranked_ids = {r["id"] for r in ranks if r["id"] is not None}
            ranked_names = {r["team"] for r in ranks}
        report["rankings"] = len(ranks)
    except (RuntimeError, OSError, ValueError) as error:
        report["problems"].append(f"rankings: {error}")

    # 1b. the rankings as they stood on 1 January of each year, read once each. A snapshot only counts
    # if World Rugby says it's for a date within 60 days of the one asked for: if the date is ignored
    # and today's rankings come back, using them for old games would let the backtest see the future.
    hpath = DATA / "worldrugby_rankings_history.json"
    history = load(hpath, {"snapshots": {}})
    snaps = history.setdefault("snapshots", {})
    report["history"] = {}
    for year in range(FIRST_YEAR, now.year + 1):
        want = f"{year}-01-01"
        if want in snaps:
            continue
        try:
            body = client.get("/rankings/mru", date=want)
        except (RuntimeError, OSError, ValueError) as error:
            report["problems"].append(f"rankings {want}: {error}")
            continue
        eff, ranks = effective_date(body), parse_rankings(body)
        ok = bool(ranks and eff and abs((datetime.fromisoformat(eff) - datetime.fromisoformat(want)).days) <= 60)
        report["history"][want] = {"effective": eff, "teams": len(ranks), "used": ok}
        if ok:
            snaps[want] = {"effective": eff, "rankings": ranks}
    hpath.write_text(json.dumps(history, indent=1) + "\n")

    # 2. every men's union match, a year at a time; finished years are read once
    for year in range(FIRST_YEAR, now.year + 2):
        if year in complete:
            continue
        page, pages, kept = 0, 1, 0
        statuses: dict = {}
        while page < pages:
            try:
                body = client.get("/match", startDate=f"{year}-01-01", endDate=f"{year}-12-31", sort="asc",
                                  pageSize=PAGE_SIZE, page=page, sport="mru")
            except (RuntimeError, OSError, ValueError) as error:
                report["problems"].append(f"{year} page {page}: {error}")
                break
            info = body.get("pageInfo") or {}
            pages = int(first(info, "numPages", "totalPages", default=1) or 1)
            for m in body.get("content") or []:
                if report["sample"] is None:   # what the feed looks like, for the run summary
                    report["sample"] = {"keys": sorted(m.keys()), "teams": m.get("teams"), "status": m.get("status"),
                                        "scores": m.get("scores"), "time": m.get("time"), "events": (m.get("events") or [None])[:1]}
                rec, why = parse_match(m, now_iso, ranked_names)
                if not rec:
                    report["skipped"][why] = report["skipped"].get(why, 0) + 1
                    continue
                nations = (rec["home_wr_id"] in ranked_ids and rec["away_wr_id"] in ranked_ids) if ranked_ids else \
                          (rec["home"] in ranked_names and rec["away"] in ranked_names) if ranked_names else True
                if not nations:
                    report["skipped"]["not two ranked nations"] = report["skipped"].get("not two ranked nations", 0) + 1
                    continue
                games[rec["id"]] = rec
                kept += 1
                statuses[rec["status"]] = statuses.get(rec["status"], 0) + 1
            page += 1
        report["years"].append({"year": year, "pages": pages, "tests_kept": kept, "by_status": statuses})
        # a past year is complete once it has results; a fixture there that never got a score (called
        # off without being marked) doesn't keep it open, since it can't be played any more
        if year < now.year and kept:
            complete.add(year)

    ordered = sorted(games.values(), key=lambda g: (g["date"], g["id"]))
    gpath.write_text(json.dumps({"fetched_utc": now_iso[:19] + "Z", "source": "World Rugby", "games": ordered}, indent=1) + "\n")
    spath.write_text(json.dumps({"complete_years": sorted(complete)}, indent=1) + "\n")
    report["tests_stored"] = len(ordered)
    report["finished"] = sum(1 for g in ordered if g["home_score"] is not None)
    report["upcoming"] = sum(1 for g in ordered if g["status"] == "NS" and g["date"] >= now_iso)
    report["requests"] = client.calls
    return report


def main() -> int:
    client = Client()
    try:
        report = run(client)
    except (RuntimeError, OSError, ValueError) as error:
        report = {"failed": str(error), "requests": client.calls}
    print(json.dumps(report, indent=2, ensure_ascii=False, default=str))
    return 0 if "failed" not in report else 1


if __name__ == "__main__":
    sys.exit(main())
