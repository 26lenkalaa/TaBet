"""Read regular-season games from the nflverse schedule CSV."""

import csv
from dataclasses import dataclass
from datetime import date
from pathlib import Path


# Keep franchise ratings across relocations.
TEAM_ALIASES = {"OAK": "LV", "SD": "LAC", "STL": "LA", "LAR": "LA"}
REQUIRED = {
    "game_id", "season", "game_type", "gameday", "home_team",
    "away_team", "home_score", "away_score", "location",
}


def team_code(value: str) -> str:
    code = value.strip().upper()
    return TEAM_ALIASES.get(code, code)


def _days(value: str | None) -> int | None:
    """Rest days from nflverse; blank or NA means unknown."""
    try:
        days = int(value) if value not in (None, "", "NA") else None
    except ValueError:
        return None
    return days if days is not None and days > 0 else None


def _text(value: str | None) -> str:
    return "" if value in (None, "NA") else value.strip()


@dataclass(frozen=True)
class Fixture:
    """A regular-season game, played or not. Quarterbacks are nflverse's listed starters."""
    game_id: str
    season: int
    game_date: date
    home_team: str
    away_team: str
    neutral: bool
    home_rest: int | None = None
    away_rest: int | None = None
    home_qb_id: str = ""
    away_qb_id: str = ""
    home_qb: str = ""
    away_qb: str = ""
    kickoff_et: str = ""   # HH:MM, US Eastern, as nflverse lists it


@dataclass(frozen=True)
class Game:
    game_id: str
    season: int
    game_date: date
    home_team: str
    away_team: str
    home_score: int
    away_score: int
    neutral: bool
    home_moneyline: str = ""
    away_moneyline: str = ""
    home_rest: int | None = None
    away_rest: int | None = None
    home_qb_id: str = ""
    away_qb_id: str = ""
    home_qb: str = ""
    away_qb: str = ""

    @property
    def home_result(self) -> float:
        if self.home_score == self.away_score:
            return 0.5
        return float(self.home_score > self.away_score)


def _rows(path: Path):
    with path.open(newline="", encoding="utf-8-sig") as file:
        reader = csv.DictReader(file)
        missing = REQUIRED - set(reader.fieldnames or [])
        if missing:
            raise ValueError(f"Missing CSV columns: {', '.join(sorted(missing))}")
        for row in reader:
            if row["game_type"] == "REG":
                yield reader.line_num, row


def _fixture(row: dict[str, str], line: int) -> Fixture:
    try:
        fixture = Fixture(
            row["game_id"], int(row["season"]), date.fromisoformat(row["gameday"]),
            team_code(row["home_team"]), team_code(row["away_team"]), row["location"] == "Neutral",
            _days(row.get("home_rest")), _days(row.get("away_rest")),
            _text(row.get("home_qb_id")), _text(row.get("away_qb_id")),
            _text(row.get("home_qb_name")), _text(row.get("away_qb_name")),
            _text(row.get("gametime")),
        )
    except (TypeError, ValueError) as error:
        raise ValueError(f"Invalid game on CSV line {line}: {error}") from error
    if (
        not all((fixture.game_id, fixture.home_team, fixture.away_team))
        or fixture.home_team == fixture.away_team
        or row["location"] not in ("Home", "Neutral")
    ):
        raise ValueError(f"Invalid game on CSV line {line}.")
    return fixture


def load_games(path: Path) -> list[Game]:
    """Completed regular-season games, oldest first."""
    games: list[Game] = []
    seen: set[str] = set()
    for line, row in _rows(path):
        if row["home_score"] == "" and row["away_score"] == "":
            continue  # The schedule also includes future games.
        f = _fixture(row, line)
        try:
            home_score, away_score = int(row["home_score"]), int(row["away_score"])
        except ValueError as error:
            raise ValueError(f"Invalid game on CSV line {line}: {error}") from error
        if min(home_score, away_score) < 0:
            raise ValueError(f"Invalid game on CSV line {line}.")
        if f.game_id in seen:
            raise ValueError(f"Duplicate game: {f.game_id}")
        seen.add(f.game_id)
        games.append(Game(
            f.game_id, f.season, f.game_date, f.home_team, f.away_team, home_score, away_score, f.neutral,
            row.get("home_moneyline") or "", row.get("away_moneyline") or "",
            f.home_rest, f.away_rest, f.home_qb_id, f.away_qb_id, f.home_qb, f.away_qb,
        ))
    if not games:
        raise ValueError("No completed regular-season games found.")
    return sorted(games, key=lambda game: (game.game_date, game.game_id))


def load_fixtures(path: Path) -> list[Fixture]:
    """Unplayed regular-season games, soonest first."""
    fixtures = [_fixture(row, line) for line, row in _rows(path) if row["home_score"] == "" and row["away_score"] == ""]
    return sorted(fixtures, key=lambda f: (f.game_date, f.kickoff_et, f.game_id))
