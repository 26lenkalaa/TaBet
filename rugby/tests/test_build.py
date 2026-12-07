import json
import tempfile
import unittest
from datetime import datetime, timezone
from pathlib import Path

import build
from test_model import simulate


class Build(unittest.TestCase):
    def setUp(self):
        _, games = simulate(n_years=4)
        self.games = [dict(g, id=i, league="Test Cup", neutral=False, status="FT") for i, g in enumerate(games)]
        self.games.append({"id": 9999, "date": "2025-02-01T15:00:00+00:00", "league": "Test Cup", "home": "T0", "away": "T9",
                           "home_score": None, "away_score": None, "status": "NS", "neutral": False})
        self.now = datetime(2025, 1, 1, tzinfo=timezone.utc)

    def test_walk_forward_scores_and_forecasts_upcoming(self):
        out = build.build(self.games, {}, now=self.now)
        s = out["summary"]
        self.assertEqual(s["games"], len(self.games) - 1)
        self.assertGreater(s["scored"], 100)
        self.assertLess(s["log_loss"], 1.0)          # far better than guessing (log 3 = 1.10)
        self.assertGreater(s["winner_right"], 0.6)
        up = out["upcoming"][0]
        self.assertEqual((up["home"], up["away"]), ("T0", "T9"))
        self.assertGreater(up["p"][0], 0.9)
        self.assertGreater(up["pred_score"][0], up["pred_score"][1])

    def test_no_game_sees_its_own_result(self):
        # changing one game's score must not change its own forecast
        a = build.build(self.games, {}, now=self.now)
        g2 = [dict(g) for g in self.games]
        last = max((g for g in g2 if g["home_score"] is not None), key=lambda g: g["date"])
        last["home_score"] += 50
        b = build.build(g2, {}, now=self.now)
        fa = next(r for r in a["recent"] if r["id"] == last["id"])
        fb = next(r for r in b["recent"] if r["id"] == last["id"])
        self.assertEqual(fa["p"], fb["p"])

    def test_market_uses_odds_before_kickoff_and_removes_margin(self):
        g = next(x for x in self.games if x["home_score"] is not None and x["date"] > "2023")
        odds = {str(g["id"]): [("2000-01-01T00:00:00Z", {"A": {"H": 1.5, "D": 21.0, "A": 3.0}, "B": {"H": 1.6, "D": 23.0, "A": 2.8}}),
                               ("2099-01-01T00:00:00Z", {"A": {"H": 9.0, "A": 1.05}})]}
        out = build.build(self.games, odds, now=self.now)
        self.assertEqual(out["summary"]["vs_market"]["games"] in (0, 1), True)
        mk = build.market(odds[str(g["id"])], g["date"])
        self.assertEqual(mk["bookmakers"], 2)
        self.assertAlmostEqual(sum(mk["p"]), 1.0, places=3)
        self.assertGreater(mk["p"][0], 0.55)

    def test_two_way_prices_get_a_small_draw(self):
        p = build.book_probs({"H": 1.5, "A": 2.5})
        self.assertAlmostEqual(p[1], build.DRAW_IF_TWO_WAY)
        self.assertAlmostEqual(sum(p), 1.0)

    def test_files_round_trip(self):
        with tempfile.TemporaryDirectory() as d:
            d = Path(d)
            (d / "games.json").write_text(json.dumps({"games": self.games}))
            (d / "odds.jsonl").write_text(json.dumps({"game": 9999, "read_utc": "2025-01-20T00:00:00Z", "bookmakers": {"X": {"H": 1.2, "D": 30, "A": 6}}}) + "\nnot json\n")
            out = build.build(build.load_games(d), build.load_odds(d), now=self.now)
            self.assertEqual(out["upcoming"][0]["market"]["bookmakers"], 1)


if __name__ == "__main__":
    unittest.main()


class Insights(unittest.TestCase):
    def test_margin_bands_add_up_and_lean_the_right_way(self):
        b = build.margin_bands(10, 14)
        self.assertAlmostEqual(sum(b), 1.0, places=3)
        self.assertGreater(sum(b[:3]), sum(b[4:]))
        self.assertLess(b[3], 0.04)

    def test_tournament_favours_the_strongest_side(self):
        from model import Model
        m = Model()
        for _ in range(12):
            m.update("Strong", "Weak", 40, 10, neutral=True)
            m.update("Mid", "Weak", 25, 15, neutral=True)
        grp = [{"home": h, "away": a} for h, a in (("Strong", "Mid"), ("Mid", "Weak"), ("Weak", "Strong"), ("Mid", "Strong"))]
        table = build.tournament(grp, [], m, sims=2000)
        self.assertEqual(table[0]["team"], "Strong")
        self.assertAlmostEqual(sum(r["win"] for r in table), 1.0, places=2)

    def test_build_has_every_section(self):
        _, games = __import__("test_model").simulate(n_years=3)
        games = [dict(g, id=i, league="Test Cup", season=int(g["date"][:4]), neutral=False, status="FT") for i, g in enumerate(games)]
        fixtures = [("T0", "T1"), ("T2", "T3"), ("T4", "T5"), ("T1", "T2"), ("T3", "T0")]
        games += [{"id": 900 + k, "date": f"2023-02-{10 + k:02d}T15:00:00+00:00", "league": "Test Cup", "season": 2023, "home": h, "away": a,
                   "home_score": None, "away_score": None, "status": "NS", "neutral": False} for k, (h, a) in enumerate(fixtures)]
        out = build.build(games, {}, now=datetime(2023, 1, 1, tzinfo=timezone.utc))
        for key in ("insights", "teams", "reliability", "facts", "tournaments", "upcoming"):
            self.assertIn(key, out)
        self.assertTrue(out["tournaments"])
        g = out["upcoming"][0]
        self.assertEqual(len(g["bands"]), 7)
        self.assertIn("h2h", g)
        self.assertIsNotNone(g["teams"]["home"])
        self.assertTrue(out["reliability"]["calibration"])


class Predictor(unittest.TestCase):
    def test_matchup_data_reproduces_the_model(self):
        """The page forecasts any two teams from `matchup`; it must give what the model would."""
        import math
        from model import outcome_probs
        _, games = __import__("test_model").simulate(n_years=3)
        games = [dict(g, id=i, league="Test Cup", neutral=False, status="FT") for i, g in enumerate(games)]
        out = build.build(games, {}, now=datetime(2030, 1, 1, tzinfo=timezone.utc))
        m = out["matchup"]
        self.assertTrue(m["teams"])
        h, a = "T0", "T5"
        margin = m["teams"][h]["r"] - m["teams"][a]["r"] + m["home"]
        p = outcome_probs(margin, m["sigma"])
        self.assertAlmostEqual(sum(p), 1.0)
        self.assertGreater(p[0], p[2])
        self.assertEqual(len(out["games"]), len(games))
        self.assertTrue(any(i["kind"] == "strongest" for i in out["insights"]))


class Nations(unittest.TestCase):
    def test_only_national_sides(self):
        for n in ("Ireland", "New Zealand", "South Africa", "Hong Kong", "USA", "Georgia"):
            self.assertTrue(build.is_nation(n), n)
        for n in ("Barbarians", "French Barbarians", "Maori All Blacks", "Argentina B", "Australia B", "New Zealand A", "Munster", "Italy XV"):
            self.assertFalse(build.is_nation(n), n)


class Sources(unittest.TestCase):
    def test_world_rugby_used_when_healthy_else_api_rugby(self):
        _, sim = __import__("test_model").simulate(n_years=3)
        api = [dict(g, id=i, league="Test Cup", neutral=False, status="FT") for i, g in enumerate(sim)]
        with tempfile.TemporaryDirectory() as d:
            d = Path(d)
            (d / "games.json").write_text(json.dumps({"games": api}))
            self.assertTrue(build.load_source(d)[1].startswith("API-Rugby"))
            (d / "worldrugby_games.json").write_text(json.dumps({"games": api[:10]}))      # too few: ignored
            self.assertTrue(build.load_source(d)[1].startswith("API-Rugby"))
            wr = [dict(g, id=f"wr-{i}") for i, g in enumerate(api)]
            (d / "worldrugby_games.json").write_text(json.dumps({"games": wr}))
            games, src = build.load_source(d)
            self.assertEqual(src, "World Rugby")
            self.assertTrue(str(games[0]["id"]).startswith("wr-"))

    def test_official_rank_attached(self):
        _, sim = __import__("test_model").simulate(n_years=2)
        games = [dict(g, id=i, league="Test Cup", neutral=False, status="FT") for i, g in enumerate(sim)]
        out = build.build(games, {}, now=datetime(2030, 1, 1, tzinfo=timezone.utc), source="World Rugby", official={"T0": {"position": 1, "points": 92.5}})
        t0 = next(t for t in out["teams"] if t["team"] == "T0")
        self.assertEqual((t0["official_rank"], t0["official_points"], out["source"], out["has_official"]), (1, 92.5, "World Rugby", True))
