"""Margin and rest variants, the pregame log, quarterback flags and the site export."""

import tempfile
import unittest
from datetime import date, datetime, timezone
from pathlib import Path

from data import Fixture, Game, load_fixtures, load_games
from export_site import build_payload, prospective_record
from model import VARIANTS, Elo, forecast, margin_multiplier, probability, rest_points
from prospective import append, due, eastern_offset, kickoff_utc, read_log
from qb import expected, last_starters, not_usual_games

HEADER = ("game_id,season,game_type,week,gameday,gametime,home_team,away_team,home_score,away_score,location,"
          "home_rest,away_rest,home_qb_id,away_qb_id,home_qb_name,away_qb_name,home_moneyline,away_moneyline\n")
ROWS = (
    "2024_01_BAL_KC,2024,REG,1,2024-09-08,13:00,KC,BAL,24,17,Home,7,7,q1,q2,Pat,Lamar,-150,130\n"
    "2025_01_BAL_KC,2025,REG,1,2025-09-07,13:00,KC,BAL,17,24,Home,7,7,q1,q2,Pat,Lamar,-150,130\n"
    "2025_02_KC_BAL,2025,REG,2,2025-09-14,20:20,BAL,KC,10,13,Home,7,7,q2,q3,Lamar,Carson,-200,170\n"
    "2025_03_BAL_KC,2025,REG,3,2025-09-21,16:25,KC,BAL,,,Home,14,7,q1,q2,Pat,Lamar,,\n"
)


def write(folder: str, rows: str = ROWS) -> Path:
    path = Path(folder) / "games.csv"
    path.write_text(HEADER + rows, encoding="utf-8")
    return path


def game(home_score: int, away_score: int, day: str = "2025-09-07") -> Game:
    d = date.fromisoformat(day)
    return Game("g" + day, d.year, d, "KC", "BAL", home_score, away_score, False)


class VariantTests(unittest.TestCase):
    def test_rest_points_are_capped_and_missing_is_zero(self) -> None:
        self.assertAlmostEqual(rest_points(14, 7), 25)
        self.assertAlmostEqual(rest_points(4, 30), -25)
        self.assertEqual(rest_points(None, 7), 0)
        self.assertEqual(rest_points(7, 7), 0)

    def test_margin_multiplier(self) -> None:
        self.assertGreater(margin_multiplier(31, 3, 0), margin_multiplier(10, 7, 0))
        # The same win counts for less when the winner was already the big favourite.
        self.assertLess(margin_multiplier(28, 7, 200), margin_multiplier(28, 7, -200))
        self.assertGreater(margin_multiplier(20, 20, 0), 0)   # a tie still moves ratings a little

    def test_baseline_is_the_default_and_ignores_margin_and_rest(self) -> None:
        self.assertFalse(Elo().settings.margin or Elo().settings.rest)
        narrow, blowout = Elo(), Elo()
        narrow.update(game(20, 17), 0.5)
        blowout.update(game(45, 3), 0.5)
        self.assertEqual(narrow.ratings, blowout.ratings)
        self.assertEqual(Elo().home_probability("KC", "BAL", False, 14, 7), probability(55))

    def test_margin_variant_moves_ratings_more_for_bigger_wins(self) -> None:
        narrow, blowout = Elo(VARIANTS["margin"]), Elo(VARIANTS["margin"])
        narrow.update(game(20, 17), 0.5, 0)
        blowout.update(game(45, 3), 0.5, 0)
        self.assertGreater(blowout.ratings["KC"], narrow.ratings["KC"])
        self.assertAlmostEqual(sum(blowout.ratings.values()), 3000)   # points only move between teams

    def test_rest_variant_adds_rest_to_the_gap(self) -> None:
        history = [game(24, 17, "2024-09-08")]
        result = forecast(history, "KC", "BAL", date(2025, 9, 7), 2025, False, 14, 7, VARIANTS["rest"])
        parts = result["explain"]
        self.assertAlmostEqual(parts["rest"], 25.0)
        self.assertAlmostEqual(parts["gap"], parts["home_rating"] - parts["away_rating"] + 55 + 25, places=0)
        self.assertAlmostEqual(result["outcome_probabilities"]["home"], probability(parts["gap"]), places=3)
        missing = forecast(history, "KC", "BAL", date(2025, 9, 7), 2025, False, None, 7, VARIANTS["rest"])
        self.assertTrue(missing["explain"]["rest_missing"])


class ProspectiveTests(unittest.TestCase):
    def test_eastern_time(self) -> None:
        self.assertEqual(eastern_offset(date(2026, 9, 13)), -4)
        self.assertEqual(eastern_offset(date(2026, 12, 6)), -5)
        f = Fixture("x", 2025, date(2025, 9, 21), "KC", "BAL", False, kickoff_et="16:25")
        self.assertEqual(kickoff_utc(f), datetime(2025, 9, 21, 20, 25, tzinfo=timezone.utc))

    def test_logs_once_inside_the_window_and_never_after_kickoff(self) -> None:
        with tempfile.TemporaryDirectory() as folder:
            source, log = write(folder), Path(folder) / "log.jsonl"
            self.assertEqual(due(source, datetime(2025, 9, 20, 12, tzinfo=timezone.utc), log), [])  # too early
            now = datetime(2025, 9, 21, 12, tzinfo=timezone.utc)
            entries = due(source, now, log)
            self.assertEqual([e["game_id"] for e in entries], ["2025_03_BAL_KC"])
            e = entries[0]
            self.assertEqual(e["created_at"], "2025-09-21T12:00:00Z")
            self.assertEqual(e["history_through"], "2025-09-14")
            self.assertEqual(e["explain"]["home_rest"], 14)
            self.assertTrue(e["qb"]["home"]["listed"])
            append(entries, log)
            self.assertEqual(due(source, now, log), [])   # already logged
            self.assertEqual(due(source, datetime(2025, 9, 21, 21, tzinfo=timezone.utc), Path(folder) / "new.jsonl"), [])  # after kickoff
            first = log.read_text(encoding="utf-8")
            append([{**e, "game_id": "other"}], log)
            self.assertTrue(log.read_text(encoding="utf-8").startswith(first))   # append-only

    def test_result_is_attached_without_touching_the_log(self) -> None:
        with tempfile.TemporaryDirectory() as folder:
            source, log = write(folder), Path(folder) / "log.jsonl"
            append(due(source, datetime(2025, 9, 21, 12, tzinfo=timezone.utc), log), log)
            before = log.read_bytes()
            played = write(folder, ROWS.replace("2025-09-21,16:25,KC,BAL,,,", "2025-09-21,16:25,KC,BAL,27,20,"))
            record = prospective_record(read_log(log), load_games(played))
            self.assertEqual(record["games"][0]["result"], {"home_score": 27, "away_score": 20})
            self.assertEqual(record["scored"], 1)
            self.assertEqual(log.read_bytes(), before)


class QuarterbackTests(unittest.TestCase):
    def test_usual_starter_returning_is_not_a_change(self) -> None:
        with tempfile.TemporaryDirectory() as folder:
            source = write(folder)
            games, fixture = load_games(source), load_fixtures(source)[0]
        flags = expected(fixture, last_starters(games))
        # KC: Pat twice, Carson last game, Pat expected back.
        self.assertEqual(flags["home"]["status"], "usual_returns")
        self.assertFalse(flags["home"]["changed"])
        self.assertEqual((flags["home"]["last"], flags["home"]["usual"]), ("Carson", "Pat"))
        self.assertEqual(flags["away"]["status"], "usual")
        self.assertEqual(not_usual_games(games), {"2025_02_KC_BAL"})

    def test_backup_stays_flagged_until_he_is_the_usual_starter(self) -> None:
        def start(week: int, qb: str) -> Game:
            d = date(2026, 9, 6) + (date(2026, 9, 13) - date(2026, 9, 6)) * (week - 1)
            return Game(f"2026_{week:02d}", 2026, d, "NE", "MIA", 20, 17, False,
                        home_qb_id=qb, away_qb_id="mia", home_qb=qb, away_qb="mia")
        def fixture(week: int, qb: str) -> Fixture:
            return Fixture("next", 2026, date(2026, 12, 31), "NE", "MIA", False, home_qb_id=qb, home_qb=qb,
                           away_qb_id="mia", away_qb="mia")
        games = [start(w, "Maye") for w in range(1, 8)] + [start(8, "DeVito")]
        last = last_starters(games)
        backup = expected(fixture(9, "DeVito"), last)["home"]
        self.assertEqual((backup["status"], backup["usual"], backup["usual_starts"]), ("not_usual", "Maye", 7))
        self.assertTrue(backup["changed"])          # the old rule said "same starter"
        self.assertEqual(expected(fixture(9, "Maye"), last)["home"]["status"], "usual_returns")
        self.assertEqual(not_usual_games(games), {"2026_08"})
        # A backup becomes the usual starter only once he has as many starts this season (ties: most recent).
        games += [start(w, "DeVito") for w in range(9, 14)]            # DeVito 6, Maye 7
        self.assertEqual(expected(fixture(14, "DeVito"), last_starters(games))["home"]["status"], "not_usual")
        games.append(start(14, "DeVito"))                                # 7 each
        self.assertEqual(expected(fixture(15, "DeVito"), last_starters(games))["home"]["status"], "usual")

    def test_starter_back_from_injury_in_a_new_season_is_usual(self) -> None:
        def start(season: int, week: int, qb: str) -> Game:
            d = date(season, 9, 6) + (date(2026, 9, 13) - date(2026, 9, 6)) * (week - 1)
            return Game(f"{season}_{week:02d}", season, d, "CIN", "MIA", 20, 17, False,
                        home_qb_id=qb, away_qb_id="mia", home_qb=qb, away_qb="mia")
        games = [start(2023, w, "Burrow") for w in range(1, 11)] + [start(2023, w, "Browning") for w in range(11, 18)]
        fixture = Fixture("2024_01", 2024, date(2024, 9, 8), "CIN", "MIA", False, home_qb_id="Burrow", home_qb="Burrow",
                          away_qb_id="mia", away_qb="mia")
        flags = expected(fixture, last_starters(games))["home"]
        self.assertEqual((flags["status"], flags["usual"], flags["last"]), ("usual_returns", "Burrow", "Browning"))


class ExportTests(unittest.TestCase):
    def test_payload_explains_every_forecast(self) -> None:
        with tempfile.TemporaryDirectory() as folder:
            payload = build_payload(write(folder), [2025], date(2025, 9, 20), Path(folder) / "none.jsonl")
        up = payload["upcoming"][0]
        self.assertEqual(up["kickoff_utc"], "2025-09-21T20:25Z")
        self.assertIn("baseline_p_home", up)
        self.assertAlmostEqual(up["outcome_probabilities"]["home"], probability(up["explain"]["gap"]), places=3)
        row = payload["reports"][0]["games"][0]
        self.assertIn("explain", row)
        self.assertIn("baseline_p_home", row)
        self.assertEqual(payload["prospective"]["logged"], 0)


if __name__ == "__main__":
    unittest.main()
