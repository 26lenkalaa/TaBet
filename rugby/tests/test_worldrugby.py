import json
import tempfile
import unittest
from datetime import datetime, timezone
from pathlib import Path

import worldrugby as wr


def match(mid, home, away, hid, aid, when, status="C", scores=(20, 10), label="Six Nations 2025", venue="Ireland"):
    ms = int(datetime.fromisoformat(when).replace(tzinfo=timezone.utc).timestamp() * 1000)
    return {"matchId": mid, "teams": [{"id": hid, "name": home, "abbreviation": home[:3].upper()}, {"id": aid, "name": away, "abbreviation": away[:3].upper()}],
            "scores": list(scores) if scores else None, "status": status, "time": {"millis": ms, "label": when[:10]},
            "events": [{"label": label}], "venue": {"name": "Ground", "country": venue}}


class FakeClient:
    """Two pages for 2025, an upcoming 2027 fixture, a club match and a sevens side to filter out."""
    def __init__(self):
        self.calls = 0
    def get(self, path, **params):
        self.calls += 1
        if path == "/rankings/mru" and params.get("date"):
            if params["date"] == "2023-01-01":      # one snapshot where the date is ignored: today's comes back
                return {"effective": {"label": "2026-12-01"}, "entries": [{"pos": 1, "pts": 90, "team": {"id": 1, "name": "Ireland"}}]}
            return {"effective": {"label": params["date"][:8] + "02"}, "entries": [{"pos": 1, "pts": 88, "team": {"id": 1, "name": "Ireland"}}]}
        if path == "/rankings/mru":
            return {"entries": [{"pos": i + 1, "pts": 90 - i, "team": {"id": tid, "name": n, "abbreviation": n[:3].upper()}}
                                for i, (tid, n) in enumerate([(1, "Ireland"), (2, "France"), (3, "Japan"), (4, "Fiji"), (5, "Samoa")])]}
        y, page = params["startDate"][:4], params["page"]
        if y == "2025" and page == 0:
            return {"pageInfo": {"numPages": 2}, "content": [match(10, "Ireland", "France", 1, 2, "2025-02-01T15:00:00"),
                                                             match(11, "Leinster", "Munster", 90, 91, "2025-03-01T15:00:00")]}
        if y == "2025" and page == 1:
            return {"pageInfo": {"numPages": 2}, "content": [match(12, "Fiji", "Samoa", 4, 5, "2025-07-05T03:00:00", venue="Japan", label="Pacific Nations Cup 2025"),
                                                             match(13, "France", "Japan", 2, 3, "2025-11-08T20:00:00", status="CC", scores=None)]}
        if y == "2027":
            return {"pageInfo": {"numPages": 1}, "content": [match(20, "France", "Ireland", 2, 1, "2027-02-05T20:10:00", status="U", scores=None, label="Six Nations 2027", venue="France")]}
        return {"pageInfo": {"numPages": 1}, "content": []}


class Parse(unittest.TestCase):
    def test_result_fixture_and_cancelled(self):
        now = "2026-12-07T00:00:00+00:00"
        r, _ = wr.parse_match(match(1, "Ireland", "France", 1, 2, "2025-02-01T15:00:00"), now)
        self.assertEqual((r["status"], r["home_score"], r["league"], r["season"]), ("FT", 20, "Six Nations", 2025))
        u, _ = wr.parse_match(match(2, "France", "Ireland", 2, 1, "2027-02-05T20:10:00", status="U", scores=None), now)
        self.assertEqual((u["status"], u["home_score"]), ("NS", None))
        c, _ = wr.parse_match(match(3, "France", "Japan", 2, 3, "2025-11-08T20:00:00", status="CC", scores=None), now)
        self.assertEqual(c["status"], "CANC")
        bad, why = wr.parse_match({"matchId": 4, "teams": []}, now)
        self.assertIsNone(bad); self.assertTrue(why)

    def test_neutral_only_at_a_world_cup_or_a_third_nation(self):
        now = "2026-12-07T00:00:00+00:00"
        self.assertTrue(wr.parse_match(match(1, "Fiji", "Samoa", 4, 5, "2025-07-05T03:00:00", venue="Japan"), now, {"Japan", "Fiji", "Samoa"})[0]["neutral"])
        self.assertFalse(wr.parse_match(match(2, "Wales", "Italy", 6, 7, "2025-03-01T15:00:00", venue="United Kingdom"), now, {"Wales", "Italy"})[0]["neutral"])
        self.assertTrue(wr.parse_match(match(3, "France", "Italy", 2, 7, "2023-09-08T19:00:00", label="Rugby World Cup 2023", venue="France"), now, {"France"})[0]["neutral"])

    def test_competition_without_year(self):
        for raw, want in (("Six Nations 2027", "Six Nations"), ("Autumn Nations Series 2025", "Autumn Nations Series"), ("Rugby Championship", "Rugby Championship")):
            self.assertEqual(wr.competition({"events": [{"label": raw}]}), want)


class Run(unittest.TestCase):
    def test_download_keeps_only_ranked_nations_and_remembers_finished_years(self):
        with tempfile.TemporaryDirectory() as d:
            wr.DATA = Path(d)
            rep = wr.run(FakeClient(), now=datetime(2026, 12, 7, tzinfo=timezone.utc))
            games = json.loads((Path(d) / "worldrugby_games.json").read_text())["games"]
            self.assertEqual(sorted(g["id"] for g in games), ["wr-10", "wr-12", "wr-13", "wr-20"])
            self.assertEqual(rep["skipped"].get("not two ranked nations"), 1)
            self.assertEqual(rep["upcoming"], 1)
            self.assertTrue(rep["sample"]["keys"])
            self.assertEqual(json.loads((Path(d) / "worldrugby_rankings.json").read_text())["rankings"][0]["team"], "Ireland")
            self.assertIn(2025, json.loads((Path(d) / "worldrugby_state.json").read_text())["complete_years"])
            hist = json.loads((Path(d) / "worldrugby_rankings_history.json").read_text())["snapshots"]
            self.assertIn("2022-01-01", hist)
            self.assertNotIn("2023-01-01", hist)            # the ignored date wasn't trusted
            self.assertFalse(rep["history"]["2023-01-01"]["used"])
            again = FakeClient()
            wr.run(again, now=datetime(2026, 12, 7, tzinfo=timezone.utc))
            self.assertLess(again.calls, 9)   # finished years and saved snapshots aren't read again


if __name__ == "__main__":
    unittest.main()
