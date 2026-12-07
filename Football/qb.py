"""Quarterback availability: shown on the site, never a forecast input (yet).

nflverse lists who started each past game and, for games about a week away, the expected starter.
A flag means the expected starter differs from the quarterback who started the team's last game.
"""

from data import Fixture, Game


def last_starters(games: list[Game]) -> dict[str, dict[str, str]]:
    """Each team's starter in its most recent completed game (any season)."""
    last: dict[str, dict[str, str]] = {}
    for game in sorted(games, key=lambda g: (g.game_date, g.game_id)):
        for team, qb_id, name in ((game.home_team, game.home_qb_id, game.home_qb), (game.away_team, game.away_qb_id, game.away_qb)):
            if qb_id or name:
                last[team] = {"id": qb_id, "name": name, "date": game.game_date.isoformat(), "season": str(game.season)}
    return last


def expected(fixture: Fixture, last: dict[str, dict[str, str]]) -> dict[str, object]:
    """Expected starters for an upcoming game and whether either differs from the team's last starter."""
    out: dict[str, object] = {}
    for side, team, qb_id, name in (("home", fixture.home_team, fixture.home_qb_id, fixture.home_qb),
                                    ("away", fixture.away_team, fixture.away_qb_id, fixture.away_qb)):
        prev = last.get(team)
        listed = bool(qb_id or name)
        changed = bool(listed and prev and (qb_id and prev["id"] and qb_id != prev["id"] or not qb_id and name != prev["name"]))
        out[side] = {"expected": name or None, "listed": listed, "last": prev["name"] if prev else None,
                     "last_date": prev["date"] if prev else None, "changed": changed,
                     # A new season's first game is compared with last season's final starter.
                     "new_season": bool(prev and prev["season"] != str(fixture.season))}
    return out


def changes_in_games(games: list[Game]) -> set[str]:
    """Past games where either team started a different quarterback from its previous game that season."""
    last: dict[tuple[int, str], str] = {}
    changed: set[str] = set()
    for game in sorted(games, key=lambda g: (g.game_date, g.game_id)):
        for team, qb in ((game.home_team, game.home_qb_id), (game.away_team, game.away_qb_id)):
            key = (game.season, team)
            if qb and key in last and last[key] != qb:
                changed.add(game.game_id)
            if qb:
                last[key] = qb
    return changed
