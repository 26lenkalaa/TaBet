import numpy as np
import pandas as pd

from tabet import defxi as D

T0 = pd.Timestamp("2025-08-16 14:00", tz="UTC")


def _app():
    """Team 'a' plays 7 weekly matches with the same DEF (1) and MID (2); 3 is a DEF who only played once."""
    rows = []
    for i in range(7):
        ko = T0 + pd.Timedelta(days=7 * i)
        rows += [{"match_id": f"m{i}", "season": "2025-26", "kickoff_utc": ko, "team_id": "a", "player_code": 1,
                  "position": "DEF", "minutes": 90.0, "started": 1.0, "def_contrib": 8.0},
                 {"match_id": f"m{i}", "season": "2025-26", "kickoff_utc": ko, "team_id": "a", "player_code": 2,
                  "position": "MID", "minutes": 90.0, "started": 1.0, "def_contrib": 4.0},
                 {"match_id": f"m{i}", "season": "2025-26", "kickoff_utc": ko, "team_id": "b", "player_code": 9,
                  "position": "DEF", "minutes": 90.0, "started": 1.0, "def_contrib": 4.0}]
    rows.append({"match_id": "m0", "season": "2025-26", "kickoff_utc": T0, "team_id": "b", "player_code": 3,
                 "position": "DEF", "minutes": 90.0, "started": 0.0, "def_contrib": 20.0})
    return pd.DataFrame(rows)


def test_a_player_with_no_minutes_rates_at_the_position_mean():
    s = D._state(D._played(_app()), T0 + pd.Timedelta(days=50), "2025-26")
    assert D.block([(99, "DEF")], s) == 1.0
    assert D.block([(99, "GK")], s) != D.block([(99, "GK")], s)    # no DEF/MID -> NaN


def test_shrinkage_pulls_a_short_record_toward_the_mean():
    s = D._state(D._played(_app()), T0 + pd.Timedelta(days=50), "2025-26")
    one_game = D.block([(3, "DEF")], s)                   # 20 per 90 in one match, far above the mean
    assert 1.0 < one_game < 1.1


def test_defxi_is_zero_until_five_earlier_blocks_and_uses_only_earlier_matches():
    app = _app()
    rows = pd.DataFrame({"match_id": [f"m{i}" for i in range(7)], "team_id": "a", "opponent_id": "b",
                         "cutoff_utc": [T0 + pd.Timedelta(days=7 * i) for i in range(7)], "season": "2025-26"})
    hb = D.history_blocks(app, rows)
    dx = D.history_defxi(hb).set_index("match_id")["defxi"]
    assert "m0" not in dx.index                                     # no earlier matches, no block
    assert (dx.loc[["m1", "m2", "m3", "m4", "m5"]] == 0).all()     # fewer than 5 earlier blocks
    assert "m6" in dx.index
    # an XI weaker than usual (the DEF swapped for an unknown player) has a negative DEFXI
    late = T0 + pd.Timedelta(days=60)
    usual = D.live_defxi("a", [(1, "DEF"), (2, "MID")], app, hb, late, "2025-26")
    weaker = D.live_defxi("a", [(99, "DEF"), (2, "MID")], app, hb, late, "2025-26")
    assert weaker < usual and np.isfinite(usual)
