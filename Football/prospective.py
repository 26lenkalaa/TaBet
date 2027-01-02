"""Save NFL forecasts before kickoff, so the record can't be improved afterwards.

Each run logs every game that kicks off within the next WINDOW_HOURS and isn't logged yet for the
current model version. The log is append-only: lines are never edited or removed, and results are
attached when the site is built (export_site.py), not written into the log.

    python Football/prospective.py --data Football/res/games.csv            # log what is due
    python Football/prospective.py --dry-run --now 2026-12-07T18:00:00Z     # show what would be logged
"""

import argparse
import hashlib
import json
from datetime import date, datetime, timedelta, timezone
from pathlib import Path

from data import Fixture, load_fixtures, load_games
from model import SITE_VARIANT, VARIANTS, forecast
from qb import expected, last_starters

ROOT = Path(__file__).resolve().parent
LOG = ROOT / "results" / "prospective" / "log.jsonl"
WINDOW_HOURS = 12   # log late, so the forecast has every earlier result, but always before kickoff
MODEL_VERSION = f"elo-{SITE_VARIANT}-v2"


def _nth_sunday(year: int, month: int, n: int) -> date:
    first = date(year, month, 1)
    return first + timedelta(days=(6 - first.weekday()) % 7 + 7 * (n - 1))


def eastern_offset(day: date) -> int:
    """US Eastern UTC offset in hours: daylight time from the 2nd Sunday of March to the 1st of November."""
    return -4 if _nth_sunday(day.year, 3, 2) <= day < _nth_sunday(day.year, 11, 1) else -5


def kickoff_utc(fixture: Fixture) -> datetime | None:
    if not fixture.kickoff_et:
        return None
    hour, minute = (int(x) for x in fixture.kickoff_et.split(":")[:2])
    local = datetime(fixture.game_date.year, fixture.game_date.month, fixture.game_date.day, hour, minute)
    return (local - timedelta(hours=eastern_offset(fixture.game_date))).replace(tzinfo=timezone.utc)


def read_log(path: Path = LOG) -> list[dict[str, object]]:
    if not path.exists():
        return []
    return [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines() if line.strip()]


def stamp(moment: datetime) -> str:
    return moment.astimezone(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")


def due(source: Path, now: datetime, path: Path = LOG) -> list[dict[str, object]]:
    games = load_games(source)
    logged = {(e["game_id"], e["model_version"]) for e in read_log(path)}
    starters = last_starters([g for g in games if g.game_date < now.date()])
    sha = hashlib.sha256(source.read_bytes()).hexdigest()
    settings = VARIANTS[SITE_VARIANT]
    entries = []
    for fixture in load_fixtures(source):
        kickoff = kickoff_utc(fixture)
        if kickoff is None or not now < kickoff <= now + timedelta(hours=WINDOW_HOURS):
            continue
        if (fixture.game_id, MODEL_VERSION) in logged:
            continue
        result = forecast(games, fixture.home_team, fixture.away_team, fixture.game_date, fixture.season,
                          fixture.neutral, fixture.home_rest, fixture.away_rest, settings)
        explain = result["explain"]
        entries.append({
            "game_id": fixture.game_id, "season": fixture.season, "week": int(fixture.game_id.split("_")[1]),
            "home_team": fixture.home_team, "away_team": fixture.away_team, "neutral": fixture.neutral,
            "kickoff_utc": stamp(kickoff), "created_at": stamp(now),
            "history_through": result["history_through"],
            "model_version": MODEL_VERSION, "settings": settings.describe(),
            "p_home": result["outcome_probabilities"]["home"], "p_away": result["outcome_probabilities"]["away"],
            "explain": explain,
            "flags": {"rest_missing": bool(explain.get("rest_missing")), "kickoff_time_missing": False},
            "qb": expected(fixture, starters),
            "source_sha256": sha,
        })
    return entries


def append(entries: list[dict[str, object]], path: Path = LOG) -> None:
    if not entries:
        return
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("a", encoding="utf-8", newline="\n") as file:
        for entry in entries:
            file.write(json.dumps(entry, separators=(",", ":"), sort_keys=True) + "\n")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--data", type=Path, default=ROOT / "res" / "games.csv")
    parser.add_argument("--now", type=lambda s: datetime.fromisoformat(s.replace("Z", "+00:00")),
                        default=None, help="UTC time to log at (default: now); only with --dry-run")
    parser.add_argument("--log", type=Path, default=LOG)
    parser.add_argument("--dry-run", action="store_true")
    args = parser.parse_args()
    if args.now is not None and not args.dry_run:
        parser.error("--now is only for --dry-run: real entries are stamped with the real time.")
    now = args.now or datetime.now(timezone.utc)
    entries = due(args.data, now, args.log)
    if not args.dry_run:
        append(entries, args.log)
    for e in entries:
        print(f"{'would log' if args.dry_run else 'logged'} {e['game_id']}  kickoff {e['kickoff_utc']}  home {e['p_home']:.3f}")
    print(f"{len(entries)} game(s) {'due' if args.dry_run else 'logged'} at {stamp(now)}.")


if __name__ == "__main__":
    main()
