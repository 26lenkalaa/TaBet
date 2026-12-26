"""v4 model: the situational model (v3) plus who is missing.

v3 rates whole teams, so a team missing its best player is predicted as if he were playing. v4 looks at
each team's recent rotation, sees who is not playing, and lowers the team's expected points (and raises its
opponent's) by what those players usually add.

How much a player adds comes from the box score, split into an offensive and a defensive part of John
Hollinger's Game Score (points-equivalent per game):

    offense = PTS + 0.4 FGM - 0.7 FGA - 0.4 (FTA - FTM) + 0.7 OREB + 0.7 AST - TOV
    defense = 0.3 DREB + STL + 0.7 BLK - 0.4 PF

Each player's per-minute rate is an average over his recent games (newer games count more: half-life
HALF_LIFE_GAMES), weighted by minutes and pulled toward a bench player's rate until he has played
PRIOR_MINUTES (so a few good nights do not make a star). His expected minutes are a shorter recent average.

For a team in a game, the rotation is the players who played in at least ROTATION_GAMES of its last
RECENT_GAMES games this season and whose latest game was for this team (a traded player stops counting).
A rotation player who does not play is missing; the team's missing value is the sum, over missing players,
of (his rate - a bench player's rate) x his expected minutes, for offense and defense separately. Players out
for weeks drop out of the rotation: by then the team's ratings already reflect playing without them.

How many real points that missing value is worth is learned, not set: from the v3 model's misses on each
team's points, in EARLIER seasons only (like v3's rest and travel effects), a ridge regression of

    team points miss ~ OFFENSE_EFFECT x (team's missing offense) + DEFENSE_EFFECT x (opponent's missing defense)

In the backtest, "missing" means "did not play", which includes late scratches nobody could have known
about before tip-off, so the backtest flatters v4 a little. For games still to come, the missing players
come from the NBA's injury report instead (upcoming_missing()): Out counts fully, Doubtful 75%,
Questionable 50%, Probable 10%.

The player logs are big and NBA.com only answers home connections, so the work that needs them
(missing_value(), team_forms()) runs on the Mac and is saved as two small files that are committed
(build_availability.py); apply() then needs only those and the v3 predictions.
"""

from __future__ import annotations

import re
import unicodedata
from collections import deque
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.stats import norm

from src.models import situational

HALF_LIFE_GAMES = 15        # a player's rate: weight halves every 15 of his games
MINUTES_HALF_LIFE = 5       # his expected minutes follow his last few games
PRIOR_MINUTES = 150.0       # minutes of bench-level play every rate starts from
RECENT_GAMES = 10           # the team's last games that define its rotation...
ROTATION_GAMES = 5          # ...and how many of them a player must have played in
BENCH_MINUTES = 12.0        # players averaging fewer minutes than this in a season set the bench rate
MIN_GAMES_TO_LEARN = 500
RIDGE = 10.0
FEATURES = ["off_missing", "opp_def_missing"]
SIDES = ("home", "away")

STATUS_WEIGHT = {"Out": 1.0, "Doubtful": 0.75, "Questionable": 0.5, "Probable": 0.1, "Available": 0.0}

BOX = ["min", "pts", "fgm", "fga", "ftm", "fta", "oreb", "dreb", "ast", "stl", "blk", "tov", "pf"]


def load_players(raw_dir: Path, pattern: str = "players_*.csv") -> pd.DataFrame:
    """Every player game in raw_dir (fetch_player_logs.py's files), one row each, oldest first."""
    files = sorted(raw_dir.glob(pattern))
    if not files:
        raise FileNotFoundError(f"No {pattern} files in {raw_dir}. Run basketball/src/ingest/fetch_player_logs.py first.")
    raw = pd.concat([pd.read_csv(file, dtype={"GAME_ID": str}) for file in files], ignore_index=True)
    players = pd.DataFrame({
        "game_id": raw["GAME_ID"], "date": pd.to_datetime(raw["GAME_DATE"]).dt.strftime("%Y-%m-%d"),
        "player_id": raw["PLAYER_ID"].astype(int), "player": raw["PLAYER_NAME"], "team_id": raw["TEAM_ID"].astype(int),
        "season_id": raw["SEASON_ID"].astype(str),
        **{column: pd.to_numeric(raw[column.upper()], errors="coerce").fillna(0.0) for column in BOX},
    })
    return players.drop_duplicates(["game_id", "player_id"]).sort_values(["date", "game_id"]).reset_index(drop=True)


def game_score_parts(players: pd.DataFrame) -> pd.DataFrame:
    """Adds off_gs and def_gs: the offensive and defensive parts of each player's Game Score."""
    p = players
    off = p["pts"] + 0.4 * p["fgm"] - 0.7 * p["fga"] - 0.4 * (p["fta"] - p["ftm"]) + 0.7 * p["oreb"] + 0.7 * p["ast"] - p["tov"]
    defense = 0.3 * p["dreb"] + p["stl"] + 0.7 * p["blk"] - 0.4 * p["pf"]
    return players.assign(off_gs=off, def_gs=defense)


def bench_rates(players: pd.DataFrame) -> tuple[float, float]:
    """(offense, defense) Game Score per minute of players averaging under BENCH_MINUTES in a season."""
    per_season = players.groupby(["season_id", "player_id"]).agg(minutes=("min", "sum"), games=("min", "size"),
                                                                 off=("off_gs", "sum"), defense=("def_gs", "sum"))
    bench = per_season[(per_season["minutes"] / per_season["games"]) < BENCH_MINUTES]
    return float(bench["off"].sum() / bench["minutes"].sum()), float(bench["defense"].sum() / bench["minutes"].sum())


@dataclass
class PlayerForm:
    """A player's running averages after the games he has played."""
    off: float = 0.0          # decayed sums of Game Score parts and of minutes
    defense: float = 0.0
    minutes: float = 0.0
    expected_minutes: float | None = None
    team_id: int | None = None
    name: str = ""

    def rates(self, bench: tuple[float, float]) -> tuple[float, float]:
        return ((self.off + PRIOR_MINUTES * bench[0]) / (self.minutes + PRIOR_MINUTES),
                (self.defense + PRIOR_MINUTES * bench[1]) / (self.minutes + PRIOR_MINUTES))

    def add(self, row) -> None:
        keep = 0.5 ** (1 / HALF_LIFE_GAMES)
        self.off = keep * self.off + row.off_gs
        self.defense = keep * self.defense + row.def_gs
        self.minutes = keep * self.minutes + row.min
        m = 0.5 ** (1 / MINUTES_HALF_LIFE)
        self.expected_minutes = row.min if self.expected_minutes is None else m * self.expected_minutes + (1 - m) * row.min
        self.team_id = int(row.team_id)
        self.name = getattr(row, "player", self.name)


def missing_value(games: pd.DataFrame, players: pd.DataFrame, bench: tuple[float, float] | None = None
                  ) -> tuple[pd.DataFrame, dict, dict]:
    """For every game, each team's missing offense and defense (Game Score per game above a bench player)
    and who was missing. Returns (table, forms, rotations): the table has game_id, home_/away_off_missing,
    home_/away_def_missing and home_/away_missing (names); forms and rotations are the state after the last
    game (PlayerForm per player id; each team's recent games as sets of player ids), for predictions.
    """
    players = game_score_parts(players)
    bench = bench or bench_rates(players)
    by_game = {game_id: rows for game_id, rows in players.groupby("game_id", sort=False)}
    names = dict(zip(players["player_id"], players["player"]))
    forms: dict[int, PlayerForm] = {}
    recent: dict[int, deque] = {}
    season_of: dict[int, str] = {}
    out = []
    for game in games.sort_values(["date", "game_id"]).itertuples(index=False):
        rows = by_game.get(game.game_id)
        record = {"game_id": game.game_id}
        for side in SIDES:
            team = int(getattr(game, f"{side}_team_id"))
            if season_of.get(team) != game.season:          # a new season: last season's rotation is gone
                recent[team], season_of[team] = deque(maxlen=RECENT_GAMES), game.season
            played = set() if rows is None else set(rows.loc[rows["team_id"] == team, "player_id"])
            off = defense = 0.0
            missing = []
            if rows is not None:
                for player in rotation(recent[team], forms, team):
                    if player in played:
                        continue
                    form = forms[player]
                    off_rate, def_rate = form.rates(bench)
                    off += (off_rate - bench[0]) * form.expected_minutes
                    defense += (def_rate - bench[1]) * form.expected_minutes
                    missing.append(names.get(player, str(player)))
            record.update({f"{side}_off_missing": off, f"{side}_def_missing": defense, f"{side}_missing": missing})
        out.append(record)
        if rows is None:
            continue
        for row in rows.itertuples(index=False):
            forms.setdefault(int(row.player_id), PlayerForm()).add(row)
        for side in SIDES:
            team = int(getattr(game, f"{side}_team_id"))
            recent[team].append(set(rows.loc[rows["team_id"] == team, "player_id"]))
    return pd.DataFrame(out), forms, recent


def rotation(recent_games: deque, forms: dict, team: int) -> list[int]:
    """Players in at least ROTATION_GAMES of the team's recent games whose latest game was for this team."""
    counts: dict[int, int] = {}
    for players in recent_games:
        for player in players:
            counts[player] = counts.get(player, 0) + 1
    return [p for p, n in counts.items() if n >= ROTATION_GAMES and forms.get(p) and forms[p].team_id == team]


def team_rows(rated: pd.DataFrame) -> pd.DataFrame:
    """Both teams of every game as rows: points miss against v3, own missing offense, opponent's missing defense."""
    parts = []
    for side, other in (("home", "away"), ("away", "home")):
        parts.append(pd.DataFrame({
            "season": rated["season"].to_numpy(),
            "miss": (rated[f"{side}_pts"] - rated[f"predicted_{side}_pts"]).to_numpy(dtype=float),
            "off_missing": rated[f"{side}_off_missing"].to_numpy(dtype=float),
            "opp_def_missing": rated[f"{other}_def_missing"].to_numpy(dtype=float),
        }))
    return pd.concat(parts, ignore_index=True)


def learn_effects(rows: pd.DataFrame) -> dict[str, float]:
    """Real points per point of missing Game Score, from games already played."""
    if len(rows) < 2 * MIN_GAMES_TO_LEARN:
        return dict.fromkeys(FEATURES, 0.0)
    x = rows[FEATURES].to_numpy(dtype=float)
    y = rows["miss"].to_numpy(dtype=float)
    effects = np.linalg.solve(x.T @ x + RIDGE * np.eye(len(FEATURES)), x.T @ y)
    return dict(zip(FEATURES, map(float, effects)))


@dataclass
class Availability:
    """The v3 model after the last game, the effects learned from every season, and each player's form."""
    v3: situational.Situational = field(default_factory=situational.Situational)
    effects: dict[str, float] = field(default_factory=lambda: dict.fromkeys(FEATURES, 0.0))
    bench: tuple[float, float] = (0.0, 0.0)
    forms: dict = field(default_factory=dict)
    recent: dict = field(default_factory=dict)

    def points_change(self, off_missing: float, opp_def_missing: float) -> float:
        """Points a team gains (negative: loses) from its own missing offense and its opponent's missing defense."""
        return self.effects["off_missing"] * off_missing + self.effects["opp_def_missing"] * opp_def_missing


def apply(rated: pd.DataFrame, missing: pd.DataFrame) -> tuple[pd.DataFrame, dict[str, float]]:
    """v4 from v3: `rated` has v3's predictions (situational.rate_games() or backtest.build_table() with
    the situational model), `missing` is missing_value()'s table. Each season's effects are learned from
    the seasons before it. Returns (rated with v4 predictions and the v3 ones kept as v3_*, effects learned
    from every season for games still to come)."""
    columns = ["game_id"] + [f"{side}_{kind}_missing" for side in SIDES for kind in ("off", "def")]
    names = [f"{side}_missing" for side in SIDES if f"{side}_missing" in missing.columns]
    rated = rated.drop(columns=[c for c in columns[1:] + names if c in rated.columns])
    rated = rated.merge(missing[columns + names], on="game_id", how="left")
    for column in columns[1:]:
        rated[column] = rated[column].fillna(0.0)
    for side in SIDES:
        rated[f"v3_{side}_pts"] = rated[f"predicted_{side}_pts"]
    rated["v3_margin"] = rated["predicted_margin"]

    rows = team_rows(rated)
    change = {side: pd.Series(0.0, index=rated.index) for side in SIDES}
    for season in sorted(rated["season"].unique()):
        effects = learn_effects(rows[rows["season"] < season])     # only seasons before this one
        here = rated["season"] == season
        for side, other in (("home", "away"), ("away", "home")):
            change[side][here] = (effects["off_missing"] * rated.loc[here, f"{side}_off_missing"]
                                  + effects["opp_def_missing"] * rated.loc[here, f"{other}_def_missing"])
    for side in SIDES:
        rated[f"predicted_{side}_pts"] = rated[f"v3_{side}_pts"] + change[side]
    rated["predicted_margin"] = rated["v3_margin"] + change["home"] - change["away"]
    rated["home_win_prob"] = norm.cdf(rated["predicted_margin"] / rated["margin_sd"])
    return rated, learn_effects(rows)


def team_forms(forms: dict, recent: dict, bench: tuple[float, float], codes: dict[int, str]) -> dict[str, list[dict]]:
    """Each team's current rotation (after the last game), with what each player adds per game above a bench
    player: {code: [{name, off, def, minutes}]}, best first. `codes` maps team id -> code."""
    teams = {}
    for team, games in recent.items():
        if team not in codes:
            continue
        rows = []
        for player in rotation(games, forms, team):
            form = forms[player]
            off_rate, def_rate = form.rates(bench)
            rows.append({"name": form.name, "off": round((off_rate - bench[0]) * form.expected_minutes, 2),
                         "def": round((def_rate - bench[1]) * form.expected_minutes, 2),
                         "minutes": round(form.expected_minutes, 1)})
        teams[codes[team]] = sorted(rows, key=lambda r: -(r["off"] + r["def"]))
    return teams


def name_key(name: str) -> str:
    """A player's name for matching across sources: no accents, punctuation or suffixes, lower case."""
    plain = unicodedata.normalize("NFKD", name).encode("ascii", "ignore").decode().lower()
    words = [w for w in re.sub(r"[^a-z ]", " ", plain).split() if w not in {"jr", "sr", "ii", "iii", "iv", "v"}]
    return " ".join(words)


def upcoming_missing(rotation_players: list[dict], report_players: list[dict]) -> tuple[float, float, list[dict]]:
    """A team's expected missing offense and defense from the injury report: each rotation player counts by
    how likely he is to sit (STATUS_WEIGHT). Returns (offense, defense, [{name, status}] of those counted)."""
    status = {name_key(p["player"]): p.get("status") for p in report_players}
    off = defense = 0.0
    counted = []
    for player in rotation_players:
        weight = STATUS_WEIGHT.get(status.get(name_key(player["name"])), 0.0)
        if weight:
            off += weight * player["off"]
            defense += weight * player["def"]
            counted.append({"name": player["name"], "status": status[name_key(player["name"])]})
    return off, defense, counted


def rate_games(games: pd.DataFrame, players: pd.DataFrame) -> tuple[pd.DataFrame, Availability]:
    """Replay games in date order, predicting each before learning its result (see the module docstring).

    Returns (rated, model): rated has v3's columns, the missing-value columns, the v3 predictions as
    v3_margin / v3_home_pts / v3_away_pts, and the v4 predictions in predicted_margin, home_win_prob,
    predicted_home_pts and predicted_away_pts.
    """
    rated, v3 = situational.rate_games(games)
    bench = bench_rates(game_score_parts(players))
    missing, forms, recent = missing_value(games, players, bench)
    rated, effects = apply(rated, missing)
    model = Availability(v3=v3, effects=effects, bench=bench, forms=forms, recent=recent)
    return rated, model
