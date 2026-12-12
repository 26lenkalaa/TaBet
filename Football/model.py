"""Elo for NFL winners. Odds stay outside the model.

Four variants share one engine (see docs/MODEL_COMPARISON.md for how one is chosen for the site):
  baseline     win/loss only, home field, offseason pull to 1500
  margin       + bigger wins move ratings more (FiveThirtyEight's published NFL multiplier)
  rest         + the better-rested team gets points (a full week of extra rest = 25)
  margin_rest  both
Every setting below was fixed before any comparison was run; none was tuned on results.
"""

from dataclasses import dataclass, field
from datetime import date
from itertools import groupby
from math import log
from typing import Iterator

from data import Game


START_RATING = 1500.0
HOME_ADVANTAGE = 55.0
UPDATE_RATE = 20.0
SEASON_RETENTION = 0.75
REST_POINTS_PER_DAY = 25.0 / 7   # FiveThirtyEight's bye-week bonus (25) spread over the 7 extra days
REST_CAP_DAYS = 7                # a gap of more than a week counts as a week


@dataclass(frozen=True)
class Settings:
    name: str = "baseline"
    margin: bool = False
    rest: bool = False

    def describe(self) -> dict[str, object]:
        return {
            "variant": self.name, "start_rating": START_RATING, "home_advantage": HOME_ADVANTAGE,
            "update_rate": UPDATE_RATE, "season_retention": SEASON_RETENTION,
            "margin_multiplier": "ln(|margin|+1) * 2.2 / (0.001 * winner_gap + 2.2)" if self.margin else None,
            "rest_points_per_day": round(REST_POINTS_PER_DAY, 4) if self.rest else None,
            "rest_cap_days": REST_CAP_DAYS if self.rest else None,
        }


VARIANTS = {
    "baseline": Settings("baseline"),
    "margin": Settings("margin", margin=True),
    "rest": Settings("rest", rest=True),
    "margin_rest": Settings("margin_rest", margin=True, rest=True),
}
# The variant the site publishes. Chosen by the rule in docs/MODEL_COMPARISON.md.
SITE_VARIANT = "margin_rest"  # passed the holdout check on 2026-12-07 (results/comparison.json)


def probability(gap: float) -> float:
    return 1.0 / (1.0 + 10.0 ** (-gap / 400.0))


def rest_points(home_rest: int | None, away_rest: int | None) -> float:
    if home_rest is None or away_rest is None:
        return 0.0
    days = max(-REST_CAP_DAYS, min(REST_CAP_DAYS, home_rest - away_rest))
    return days * REST_POINTS_PER_DAY


def margin_multiplier(home_score: int, away_score: int, gap: float) -> float:
    """Bigger wins count more, with diminishing returns; a big favourite's win counts less.
    gap is the home team's pregame edge in rating points (home field and rest included)."""
    margin = abs(home_score - away_score)
    winner_gap = gap if home_score > away_score else -gap if away_score > home_score else 0.0
    return log(max(margin, 1) + 1) * 2.2 / (0.001 * winner_gap + 2.2)


@dataclass
class Elo:
    settings: Settings = field(default_factory=Settings)
    ratings: dict[str, float] = field(default_factory=dict)
    season: int | None = None

    def start_season(self, season: int) -> None:
        if self.season is not None and season < self.season:
            raise ValueError("Seasons must be processed in order.")
        if self.season is not None and season != self.season:
            retention = SEASON_RETENTION ** (season - self.season)
            for team, rating in self.ratings.items():
                self.ratings[team] = START_RATING + retention * (rating - START_RATING)
        self.season = season

    def breakdown(self, home: str, away: str, neutral: bool = False,
                  home_rest: int | None = None, away_rest: int | None = None) -> dict[str, object]:
        """Every term of the forecast, so the site can show the exact sum."""
        home_rating = self.ratings.get(home, START_RATING)
        away_rating = self.ratings.get(away, START_RATING)
        home_field = 0.0 if neutral else HOME_ADVANTAGE
        rest = rest_points(home_rest, away_rest) if self.settings.rest else 0.0
        gap = home_rating - away_rating + home_field + rest
        parts: dict[str, object] = {
            "home_rating": round(home_rating, 1), "away_rating": round(away_rating, 1),
            "home_field": home_field, "rest": round(rest, 1), "gap": round(gap, 1),
            "p_home": probability(gap),
        }
        if self.settings.rest:
            parts["home_rest"], parts["away_rest"] = home_rest, away_rest
            parts["rest_missing"] = home_rest is None or away_rest is None
        return parts

    def home_probability(self, home: str, away: str, neutral: bool = False,
                         home_rest: int | None = None, away_rest: int | None = None) -> float:
        return float(self.breakdown(home, away, neutral, home_rest, away_rest)["p_home"])

    def update(self, game: Game, home_probability: float, gap: float | None = None) -> None:
        change = UPDATE_RATE * (game.home_result - home_probability)
        if self.settings.margin:
            if gap is None:
                gap = 400.0 * log(home_probability / (1 - home_probability), 10)
            change *= margin_multiplier(game.home_score, game.away_score, gap)
        self.ratings[game.home_team] = self.ratings.get(game.home_team, START_RATING) + change
        self.ratings[game.away_team] = self.ratings.get(game.away_team, START_RATING) - change


def replay_detailed(games: list[Game], model: Elo) -> Iterator[tuple[Game, dict[str, object]]]:
    ordered = sorted(games, key=lambda game: (game.game_date, game.game_id))
    for _, day in groupby(ordered, key=lambda game: game.game_date):
        batch = list(day)
        model.start_season(batch[0].season)
        forecasts = [
            (game, model.breakdown(game.home_team, game.away_team, game.neutral, game.home_rest, game.away_rest))
            for game in batch
        ]
        # Forecast the whole day before using any of its results.
        yield from forecasts
        for game, parts in forecasts:
            model.update(game, float(parts["p_home"]), float(parts["gap"]))


def replay(games: list[Game], model: Elo) -> Iterator[tuple[Game, float]]:
    for game, parts in replay_detailed(games, model):
        yield game, float(parts["p_home"])


def rated(games: list[Game], game_date: date, season: int, settings: Settings | None = None) -> Elo:
    """Ratings using only results from before game_date, moved into season."""
    model = Elo(settings or Settings())
    history = [game for game in games if game.game_date < game_date]
    for _ in replay(history, model):
        pass
    if model.season is None:
        raise ValueError("No games before the requested date.")
    model.start_season(season)
    return model


def forecast(
    games: list[Game], home: str, away: str, game_date: date, season: int,
    neutral: bool = False, home_rest: int | None = None, away_rest: int | None = None,
    settings: Settings | None = None,
) -> dict[str, object]:
    if home == away:
        raise ValueError("Choose two different teams.")
    # NFL seasons can finish in January of the next calendar year.
    expected_season = game_date.year - (game_date.month < 8)
    if season != expected_season:
        raise ValueError(f"Use season {expected_season} for this date.")
    settings = settings or Settings()
    model = rated(games, game_date, season, settings)
    for team in (home, away):
        if team not in model.ratings:
            raise ValueError(f"No earlier games for {team}. Use its nflverse team code.")
    parts = model.breakdown(home, away, neutral, home_rest, away_rest)
    probability_home = float(parts.pop("p_home"))
    return {
        "sport": "football",
        "league": "NFL",
        "model": "elo",
        "variant": settings.name,
        "game_date": game_date.isoformat(),
        "season": season,
        "home_team": home,
        "away_team": away,
        "neutral": neutral,
        "probability_basis": "conditional_on_no_tie",
        "outcome_probabilities": {"home": probability_home, "away": 1 - probability_home},
        "history_through": max(game.game_date for game in games if game.game_date < game_date).isoformat(),
        "explain": parts,
    }
