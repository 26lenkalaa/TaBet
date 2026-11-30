"""Check snapshot cutoffs and matched-game evaluation."""

import tempfile
import unittest
from datetime import date
from pathlib import Path

from backtest import evaluate
from data import Game
from export_site import build_payload


class ExportTests(unittest.TestCase):
    def test_new_season_and_cutoff(self) -> None:
        text = (
            "game_id,season,game_type,gameday,home_team,away_team,home_score,away_score,location\n"
            "warmup,2024,REG,2024-09-01,KC,BAL,24,17,Home\n"
            "prior,2025,REG,2025-09-01,KC,BAL,17,24,Home\n"
            "future,2026,REG,2026-09-01,KC,BAL,,,Home\n"
            "later_result,2026,REG,2026-09-08,KC,BAL,99,0,Home\n"
        )
        with tempfile.TemporaryDirectory() as folder:
            source = Path(folder) / "games.csv"
            source.write_text(text)
            payload = build_payload(source, [2025, 2026], date(2026, 8, 30))
        self.assertEqual(payload["results_through"], "2025-09-01")
        self.assertEqual(len(payload["source_sha256"]), 64)
        self.assertEqual(len(payload["reports"]), 1)
        upcoming = payload["upcoming"]
        self.assertEqual(len(upcoming), 1)
        self.assertEqual(upcoming[0]["history_through"], "2025-09-01")
        self.assertAlmostEqual(sum(upcoming[0]["outcome_probabilities"].values()), 1)

    def test_accuracy_excludes_missing_odds_for_both_models(self) -> None:
        games = [
            Game("warm", 2024, date(2024, 9, 1), "KC", "BAL", 24, 17, False),
            Game("score", 2025, date(2025, 9, 1), "KC", "BAL", 24, 17, False, "-150", "+130"),
            Game("missing", 2025, date(2025, 9, 8), "KC", "BAL", 0, 24, False),
        ]
        _, summary = evaluate(games, 2025)
        self.assertEqual(summary["scored_games"], 1)
        self.assertEqual(summary["elo_accuracy"], 1)
        self.assertEqual(summary["market_accuracy"], 1)
        self.assertEqual(summary["missing_odds"], 1)


if __name__ == "__main__":
    unittest.main()
