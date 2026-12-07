"""Quarterback availability: shown on the site, never a forecast input (yet).

nflverse lists who started each past game and, for games about a week away, the expected starter.
Each starter is compared with the team's *usual* starter: the quarterback with the most starts this
season, counting last season's starts too until the team has played EARLY games (ties go to the most
recent start). Comparing with only the previous game gets injuries backwards: a backup's second start
reads as "same starter", and the regular's return reads as a change.
"""

from collections import Counter

from data import Fixture, Game

EARLY = 4   # games into a season before only this season's starts count

Start = tuple[int, str, str]   # (season, key, name)


def _key(qb_id: str, name: str) -> str:
    return qb_id or name


def _usual(history: list[Start], season: int) -> tuple[str, str, int, int, bool] | None:
    """(key, name, starts, starts counted, includes last season) of the usual starter for `season`."""
    this = [s for s in history if s[0] == season]
    pool = this if len(this) >= EARLY else [s for s in history if s[0] == season - 1] + this
    if not pool:
        pool = history[-EARLY:]                      # no recent seasons: fall back to the latest starts
    if not pool:
        return None
    counts = Counter(key for _, key, _ in pool)
    top = max(counts.values())
    for _, key, name in reversed(pool):              # most recent among the tied
        if counts[key] == top:
            return key, name, top, len(pool), len(this) < EARLY
    return None


def _starts(game: Game):
    return ((game.home_team, game.home_qb_id, game.home_qb), (game.away_team, game.away_qb_id, game.away_qb))


def _histories(games: list[Game]):
    """Yield (game, {team: starts before this game}) in date order."""
    hist: dict[str, list[Start]] = {}
    for game in sorted(games, key=lambda g: (g.game_date, g.game_id)):
        yield game, hist
        for team, qb_id, name in _starts(game):
            if qb_id or name:
                hist.setdefault(team, []).append((game.season, _key(qb_id, name), name))


def last_starters(games: list[Game]) -> dict[str, dict[str, object]]:
    """Each team's starts so far and its last starter, from completed games (any season)."""
    hist: dict[str, list[Start]] = {}
    when: dict[str, str] = {}
    for game in sorted(games, key=lambda g: (g.game_date, g.game_id)):
        for team, qb_id, name in _starts(game):
            if qb_id or name:
                hist.setdefault(team, []).append((game.season, _key(qb_id, name), name))
                when[team] = game.game_date.isoformat()
    return {team: {"id": h[-1][1], "name": h[-1][2], "date": when[team], "season": str(h[-1][0]), "history": h}
            for team, h in hist.items()}


def expected(fixture: Fixture, last: dict[str, dict[str, object]]) -> dict[str, object]:
    """Expected starters for an upcoming game, judged against each team's usual starter.

    status: "usual", "usual_returns" (the usual starter is back after someone else started the
    team's last game), "not_usual" (someone other than the usual starter) or "unknown" (no starter
    listed yet, or no earlier starts). "changed" is True only for "not_usual".
    """
    out: dict[str, object] = {}
    for side, team, qb_id, name in (("home", fixture.home_team, fixture.home_qb_id, fixture.home_qb),
                                    ("away", fixture.away_team, fixture.away_qb_id, fixture.away_qb)):
        prev = last.get(team)
        usual = _usual(prev["history"], fixture.season) if prev else None
        listed = bool(qb_id or name)
        if not listed or not usual:
            status = "unknown"
        elif _key(qb_id, name) != usual[0]:
            status = "not_usual"
        elif prev["id"] != usual[0]:
            status = "usual_returns"
        else:
            status = "usual"
        out[side] = {"expected": name or None, "listed": listed, "status": status, "changed": status == "not_usual",
                     "last": prev["name"] if prev else None, "last_date": prev["date"] if prev else None,
                     "usual": usual[1] if usual else None,
                     "usual_starts": usual[2] if usual else None,
                     "usual_games": usual[3] if usual else None,
                     "usual_incl_last_season": usual[4] if usual else None,
                     # A new season's first game is compared with last season's starters.
                     "new_season": bool(prev and prev["season"] != str(fixture.season))}
    return out


def not_usual_games(games: list[Game]) -> set[str]:
    """Past games where either team started someone other than its usual starter going into the game."""
    flagged: set[str] = set()
    for game, hist in _histories(games):
        for team, qb_id, name in _starts(game):
            usual = _usual(hist.get(team, []), game.season)
            if (qb_id or name) and usual and _key(qb_id, name) != usual[0]:
                flagged.add(game.game_id)
    return flagged
