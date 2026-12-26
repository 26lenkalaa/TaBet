"""Compare Elo and the market on the same games."""

import csv
from math import isfinite, log
from pathlib import Path

from data import Game
from model import Elo, Settings, replay_detailed


def implied_probability(value: str) -> float:
    odds = float(value)
    if not isfinite(odds) or abs(odds) < 100:
        raise ValueError("Expected American moneyline odds.")
    return 100 / (odds + 100) if odds > 0 else -odds / (100 - odds)


def market_home_probability(game: Game) -> float | None:
    try:
        home = implied_probability(game.home_moneyline)
        away = implied_probability(game.away_moneyline)
    except ValueError:
        return None
    return home / (home + away)


def log_loss(p_home: float, home_won: bool) -> float:
    p = min(max(p_home if home_won else 1 - p_home, 1e-12), 1.0)
    return -log(p)


def evaluate(games: list[Game], season: int, settings: Settings | None = None) -> tuple[list[dict[str, object]], dict[str, object]]:
    if not any(game.season < season for game in games):
        raise ValueError("Include at least one earlier season to warm up Elo.")
    rows: list[dict[str, object]] = []
    model_losses: list[float] = []
    market_losses: list[float] = []
    model_logs: list[float] = []
    market_logs: list[float] = []
    ties = missing_odds = 0
    model_correct = market_correct = 0

    for game, parts in replay_detailed([game for game in games if game.season <= season], Elo(settings or Settings())):
        if game.season != season:
            continue
        home = float(parts["p_home"])
        actual = game.home_result
        market = market_home_probability(game)
        if actual == 0.5:
            status = "tie"
            ties += 1
        elif market is None:
            status = "missing_odds"
            missing_odds += 1
        else:
            status = "scored"
            model_correct += int((home >= 0.5) == (actual == 1))
            market_correct += int((market >= 0.5) == (actual == 1))
            model_losses.append((home - actual) ** 2)
            market_losses.append((market - actual) ** 2)
            model_logs.append(log_loss(home, actual == 1))
            market_logs.append(log_loss(market, actual == 1))
        rows.append({
            "game_id": game.game_id,
            "game_date": game.game_date.isoformat(),
            "neutral": game.neutral,
            "home_team": game.home_team,
            "away_team": game.away_team,
            "home_score": game.home_score,
            "away_score": game.away_score,
            "p_home": home,
            "p_away": 1 - home,
            "market_p_home": market,
            "status": status,
            "explain": {key: value for key, value in parts.items() if key != "p_home"},
            "home_qb": game.home_qb,
            "away_qb": game.away_qb,
        })

    if not rows:
        raise ValueError(f"No completed games for season {season}.")
    count = len(model_losses)
    return rows, {
        "season": season,
        "games": len(rows),
        "scored_games": count,
        "ties": ties,
        "missing_odds": missing_odds,
        "elo_brier": sum(model_losses) / count if count else None,
        "market_brier": sum(market_losses) / count if count else None,
        "elo_accuracy": model_correct / count if count else None,
        "market_accuracy": market_correct / count if count else None,
        "elo_log_loss": sum(model_logs) / count if count else None,
        "market_log_loss": sum(market_logs) / count if count else None,
        "variant": (settings or Settings()).name,
        "baseline_brier": 0.25 if count else None,
    }


def backtest(games: list[Game], season: int, output: Path, settings: Settings | None = None) -> dict[str, object]:
    rows, summary = evaluate(games, season, settings)
    output.parent.mkdir(parents=True, exist_ok=True)
    with output.open("w", newline="", encoding="utf-8") as file:
        flat = [{**{k: v for k, v in row.items() if k != "explain"},
                 **{f"explain_{k}": v for k, v in dict(row["explain"]).items()}} for row in rows]
        writer = csv.DictWriter(file, fieldnames=list(flat[0]))
        writer.writeheader()
        writer.writerows(flat)

    return {**summary, "output": str(output)}
