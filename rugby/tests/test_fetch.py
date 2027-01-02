import json
import os
import tempfile
import unittest
from datetime import datetime, timezone
from pathlib import Path

import fetch


class FakeClient:
    """Answers like API-Rugby: leagues unwrapped, a plan limit on old seasons."""
    def __init__(self):
        self.calls, self.remaining = 0, 90
    def get(self, endpoint, **params):
        self.calls += 1
        if endpoint == "leagues":
            return {"errors": [], "response": [
                {"id": 51, "name": "Six Nations", "seasons": [{"season": 2024}, {"season": 2025}]},
                {"id": 52, "name": "Six Nations Women", "seasons": [{"season": 2025}]},
                {"id": 16, "name": "Top 14", "seasons": [{"season": 2025}]}]}
        if endpoint == "games":
            if params["season"] == 2024:
                return {"errors": {"plan": "Free plans do not have access to this season"}, "response": []}
            return {"errors": [], "response": [
                {"id": 1, "date": "2025-02-01T14:15:00+00:00", "status": {"short": "FT"}, "teams": {"home": {"name": "Ireland"}, "away": {"name": "England"}}, "scores": {"home": 27, "away": 22}},
                {"id": 2, "date": "2025-12-03T14:15:00+00:00", "status": {"short": "NS"}, "teams": {"home": {"name": "France"}, "away": {"name": "Wales"}}, "scores": {"home": None, "away": None}}]}
        if endpoint == "odds":
            return {"errors": [], "response": [{"bookmakers": [{"name": "Bet365", "bets": [{"name": "3Way Result", "values": [{"value": "Home", "odd": "1.20"}, {"value": "Draw", "odd": "26"}, {"value": "Away", "odd": "5.5"}]}]}]}]}
        return {"errors": [], "response": []}


class Fetch(unittest.TestCase):
    def test_fetch_stores_games_odds_and_state(self):
        with tempfile.TemporaryDirectory() as d:
            fetch.DATA = Path(d)
            rep = fetch.fetch(FakeClient(), now=datetime(2025, 11, 30, tzinfo=timezone.utc))
            games = json.loads((Path(d) / "games.json").read_text())["games"]
            self.assertEqual([g["id"] for g in games], [1, 2])
            self.assertEqual((games[0]["home_score"], games[1]["home_score"]), (27, None))
            self.assertEqual(rep["odds_games"], 1)
            odds = [json.loads(l) for l in (Path(d) / "odds.jsonl").read_text().splitlines()]
            self.assertEqual(odds[0]["bookmakers"]["Bet365"], {"H": 1.2, "D": 26.0, "A": 5.5})
            state = json.loads((Path(d) / "state.json").read_text())
            self.assertIn("51:2024", state["blocked"])     # the plan refused it
            # a second run skips the blocked season and spends fewer requests
            rep2 = fetch.fetch(FakeClient(), now=datetime(2025, 11, 30, tzinfo=timezone.utc))
            self.assertEqual(rep2["skipped_blocked"] + rep2["skipped_plan"], 1)

    def test_plan_range_is_remembered(self):
        class Limited(FakeClient):
            def get(self, endpoint, **params):
                if endpoint == "games" and params["season"] == 2025:
                    self.calls += 1
                    return {"errors": {"plan": "Free plans do not have access to this season, try from 2022 to 2024."}, "response": []}
                return super().get(endpoint, **params)
        with tempfile.TemporaryDirectory() as d:
            fetch.DATA = Path(d)
            fetch.fetch(Limited(), now=datetime(2025, 11, 30, tzinfo=timezone.utc))
            state = json.loads((Path(d) / "state.json").read_text())
            self.assertEqual(state["plan_range"], [2022, 2024])
            rep = fetch.fetch(Limited(), now=datetime(2026, 1, 30, tzinfo=timezone.utc))
            self.assertGreaterEqual(rep["skipped_plan"], 1)

    def test_only_mens_international_xv(self):
        self.assertTrue(fetch.is_international("Six Nations"))
        self.assertTrue(fetch.is_international("Friendly International"))
        self.assertFalse(fetch.is_international("Six Nations Women"))
        self.assertFalse(fetch.is_international("Top 14"))
        self.assertFalse(fetch.is_international("Sevens World Cup"))

    def test_two_way_market_kept(self):
        body = {"response": [{"bookmakers": [{"name": "B", "bets": [{"name": "Home/Away", "values": [{"value": "Home", "odd": "1.5"}, {"value": "Away", "odd": "2.6"}]}]}]}]}
        self.assertEqual(fetch.market_from_odds(body), {"B": {"H": 1.5, "A": 2.6}})


if __name__ == "__main__":
    unittest.main()
