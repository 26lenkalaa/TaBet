import random
import unittest

from model import Model, Params, outcome_probs, result_index


def simulate(n_years=6, seed=1):
    """Games between ten sides with fixed true strengths (points), margins ~ Normal(true gap + home, 13)."""
    rnd = random.Random(seed)
    true = {f"T{i}": 30 - 6 * i for i in range(10)}
    teams = list(true)
    games = []
    for y in range(2020, 2020 + n_years):
        for d in range(1, 41):
            h, a = rnd.sample(teams, 2)
            margin = round(rnd.gauss(true[h] - true[a] + 4, 13))
            total = max(abs(margin) + 6, round(rnd.gauss(48, 10)))
            hs = (total + margin) // 2
            games.append({"date": f"{y}-{(d % 12) + 1:02d}-{(d % 27) + 1:02d}T15:00:00+00:00", "home": h, "away": a,
                          "home_score": max(0, hs), "away_score": max(0, hs - margin)})
    games.sort(key=lambda g: g["date"])
    return true, games


class OutcomeProbs(unittest.TestCase):
    def test_sum_to_one_and_symmetric(self):
        for m in (-30, -5, 0, 3, 12, 40):
            p = outcome_probs(m, 14)
            self.assertAlmostEqual(sum(p), 1.0, places=9)
            q = outcome_probs(-m, 14)
            self.assertAlmostEqual(p[0], q[2], places=9)

    def test_draws_are_rare(self):
        self.assertLess(outcome_probs(0, 14)[1], 0.04)
        self.assertGreater(outcome_probs(0, 14)[1], 0.02)

    def test_bigger_margin_means_likelier_win(self):
        self.assertGreater(outcome_probs(10, 14)[0], outcome_probs(2, 14)[0])


class Ratings(unittest.TestCase):
    def test_recovers_the_true_order(self):
        # simulated sides never change strength, so a slow learning rate is the right one here; real
        # national sides do change, which is why the tuned default (k 0.30) learns faster
        true, games = simulate()
        m = Model(Params(k=0.10))
        for g in games:
            m.update(g["home"], g["away"], g["home_score"], g["away_score"], False, g["date"])
        order = sorted(true, key=lambda t: -m.r(t))
        self.assertEqual(order[:2], ["T0", "T1"])
        self.assertEqual(order[-1], "T9")
        # rank correlation with the true strengths (Spearman) above 0.9
        rank = {t: i for i, t in enumerate(order)}
        n = len(true)
        d2 = sum((rank[f"T{i}"] - i) ** 2 for i in range(n))
        self.assertGreater(1 - 6 * d2 / (n * (n * n - 1)), 0.9)

    def test_home_advantage_and_neutral(self):
        m = Model()
        self.assertGreater(m.forecast("A", "B")["p"][0], m.forecast("A", "B", neutral=True)["p"][0])
        self.assertAlmostEqual(m.forecast("A", "B", neutral=True)["margin"], 0.0)

    def test_score_matches_margin_direction(self):
        m = Model()
        for _ in range(10):
            m.update("Strong", "Weak", 40, 10)
        f = m.forecast("Strong", "Weak", neutral=True)
        self.assertGreater(f["score"][0], f["score"][1])
        self.assertGreater(f["p"][0], 0.8)

    def test_a_win_moves_ratings_apart(self):
        m = Model()
        m.update("A", "B", 30, 10, neutral=True)
        self.assertGreater(m.r("A"), 0)
        self.assertAlmostEqual(m.r("A"), -m.r("B"))

    def test_blowouts_are_capped(self):
        a, b = Model(), Model()
        a.update("A", "B", 90, 0, neutral=True)
        b.update("A", "B", 120, 0, neutral=True)
        self.assertAlmostEqual(a.r("A"), b.r("A"))

    def test_result_index(self):
        self.assertEqual([result_index(20, 10), result_index(15, 15), result_index(3, 9)], [0, 1, 2])


if __name__ == "__main__":
    unittest.main()
