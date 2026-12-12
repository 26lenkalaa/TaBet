"""International rugby forecasts: margin-based team ratings, win/draw/loss chances and a predicted score.

Each team's rating is in points, and has two parts:

    rating = anchor + adjustment

The anchor comes from World Rugby's official ranking points as they stood before the game
(BETA * (points - 60)), when the page has them. It places every nation on one scale, even teams
that only ever play inside their own region: without it, a side that beats its neighbours by 50
looks as strong as one that runs New Zealand close. The adjustment is what results say on top.
After each game it moves by K times the surprise, and is then pulled back towards the anchor by
PULL, so a handful of results against weak opposition can't lift a team ten places.

For a game, the expected margin is

    margin = rating(home) - rating(away) + HOME   (HOME is 0 at a neutral venue)

and the real margin is treated as Normal(margin, SIGMA). That gives the three chances directly:
a home win is a margin above +0.5, a draw is between -0.5 and +0.5 (rugby draws are rare, about
1-2% of tests, and the Normal gives about that), an away win is below -0.5.

After each game both ratings move towards what happened: by K times the surprise, with the margin
capped at CAP points so a huge mismatch against a minnow doesn't swamp everything else.

The predicted score splits an expected total around the expected margin. The expected total comes
from each side's recent points for and against (its last FORM games), shrunk towards the average.

Standard library only, like the NFL project.
"""

from __future__ import annotations

import math
from dataclasses import dataclass, field


@dataclass
class Params:
    # tuned on the 2022-23 tests (lowest log-loss on a small grid), then checked on 2024, which they never
    # saw: the winner right in 75% of 2024 tests, against 69% with the first guesses (k 0.10, home 4,
    # sigma 14, cap 35, new_season 0.85)
    k: float = 0.30        # share of the surprise each rating takes on
    home: float = 3.0      # home advantage, points
    sigma: float = 22.0    # spread of real margins around the expected margin, points
    cap: float = 80.0      # biggest margin a single game counts for
    new_season: float = 1.0    # ratings shrink by this each new calendar year (1.0: they carry over)
    beta: float = 0.0      # margin points per World Rugby ranking point (0: no anchor, the model above)
    pull: float = 0.0      # share of the adjustment given back to the anchor after each game
    form: int = 8          # games used for each side's points for and against


def ncdf(x: float) -> float:
    return 0.5 * (1.0 + math.erf(x / math.sqrt(2.0)))


def outcome_probs(margin: float, sigma: float) -> tuple[float, float, float]:
    """(home win, draw, away win) for an expected home margin."""
    away = ncdf((-0.5 - margin) / sigma)
    home = 1.0 - ncdf((0.5 - margin) / sigma)
    draw = max(0.0, 1.0 - home - away)
    return home, draw, away


@dataclass
class Model:
    p: Params = field(default_factory=Params)
    rating: dict = field(default_factory=dict)      # team -> points above average
    played: dict = field(default_factory=dict)      # team -> games seen
    recent: dict = field(default_factory=dict)      # team -> [(points for, points against)], newest last
    year: int | None = None
    totals: list = field(default_factory=list)      # recent game totals, for the average
    anchor_points: object = None   # anchor_points(team, date) -> World Rugby points, or None if unknown

    def anchor(self, team: str, date: str | None = None) -> float:
        if not self.p.beta or self.anchor_points is None:
            return 0.0
        pts = self.anchor_points(team, date)
        return self.p.beta * (pts - 60.0) if pts is not None else 0.0

    def r(self, team: str, date: str | None = None) -> float:
        """The full rating: anchor (if any) plus what results have added."""
        return self.anchor(team, date) + self.rating.get(team, 0.0)

    def _year(self, date: str | None) -> None:
        y = int(date[:4]) if date and date[:4].isdigit() else None
        if y and self.year and y > self.year:
            for t in self.rating:
                self.rating[t] *= self.p.new_season ** (y - self.year)
        if y:
            self.year = max(self.year or y, y)

    def expected_margin(self, home: str, away: str, neutral: bool, date: str | None = None) -> float:
        return self.r(home, date) - self.r(away, date) + (0.0 if neutral else self.p.home)

    def avg_total(self) -> float:
        t = self.totals[-200:]
        return sum(t) / len(t) if t else 45.0

    def expected_total(self, home: str, away: str) -> float:
        base = self.avg_total()
        parts = []
        for team in (home, away):
            rows = self.recent.get(team, [])[-self.p.form:]
            n = len(rows)
            seen = sum(f + a for f, a in rows) / n if n else base
            w = n / (n + 4)      # shrink sides with few games towards the average
            parts.append(w * seen + (1 - w) * base)
        return sum(parts) / 2

    def forecast(self, home: str, away: str, neutral: bool = False, date: str | None = None) -> dict:
        """Chances and a score, from ratings as they stand (before this game)."""
        self._year(date)
        m = self.expected_margin(home, away, neutral, date)
        ph, pd, pa = outcome_probs(m, self.p.sigma)
        total = self.expected_total(home, away)
        hs = max(0, round((total + m) / 2))
        as_ = max(0, round((total - m) / 2))
        if hs == as_ and abs(m) >= 0.5:      # a predicted draw only when the margin rounds to zero
            if m > 0: hs += 1
            else: as_ += 1
        return {"p": [ph, pd, pa], "margin": m, "total": total, "score": [hs, as_]}

    def update(self, home: str, away: str, hs: int, as_: int, neutral: bool = False, date: str | None = None) -> None:
        self._year(date)
        m = self.expected_margin(home, away, neutral, date)
        real = max(-self.p.cap, min(self.p.cap, hs - as_))
        surprise = real - m
        keep = 1.0 - self.p.pull
        self.rating[home] = keep * self.rating.get(home, 0.0) + self.p.k * surprise
        self.rating[away] = keep * self.rating.get(away, 0.0) - self.p.k * surprise
        for t, f, a in ((home, hs, as_), (away, as_, hs)):
            self.played[t] = self.played.get(t, 0) + 1
            self.recent.setdefault(t, []).append((f, a))
            del self.recent[t][:-self.p.form]
        self.totals.append(hs + as_)


def result_index(hs: int, as_: int) -> int:
    return 0 if hs > as_ else (1 if hs == as_ else 2)


def log_loss(p: list, i: int) -> float:
    return -math.log(max(p[i], 1e-9))


def brier(p: list, i: int) -> float:
    return sum((p[k] - (1.0 if k == i else 0.0)) ** 2 for k in range(3))
