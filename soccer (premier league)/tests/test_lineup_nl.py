import numpy as np
import pandas as pd

from tabet import kickoff as K
from tabet import lineup_nl as N
from tabet import shadow as S
from tabet.forecast import ADJ, XI

COMP = {"xgadj_home": [0.1, 0.05], "xgadj_away": [-0.02, 0.0], "dc_rate_home": 1.6, "dc_rate_away": 1.1, "rho": -0.05}
STX = {"coef": [0.0, 0.0, 0.05, 0.05, -0.01], "mean": [0.0, 0.0, 0.0, 0.6], "sd": [1.0, 1.0, 0.07, 0.13]}


def _st(c):
    return {"coef": STX["coef"] + [c], "mean": STX["mean"] + [0.0], "sd": STX["sd"] + [1.0]}


def _feats(h, a):
    return {"H": {"f_xi_position": h, "f_backline_opp": 0.7}, "A": {"f_xi_position": a, "f_backline_opp": None}}


def test_neg2_is_zero_unless_the_xi_is_weaker_than_usual():
    assert N.neg2(0.2) == 0 and N.neg2(0.0) == 0 and np.isclose(N.neg2(-0.3), 0.09)


def test_a_zero_coefficient_reproduces_the_xi_stage():
    rec = {"components": COMP, "xi_features": {"rotowire": _feats(0.05, -0.1)}, "pE_sources": ["rotowire"]}
    ref = S.candidates(rec, (1.6, 1.1), -0.05, {"coef": [0, 0, 0], "mean": [0, 0], "sd": [1, 1]}, STX)["rotowire"]
    got, _ = N.probs(COMP, _feats(0.05, -0.1), _st(0.0))
    assert all(np.isclose(ref[k], got[k]) for k in ref)


def test_a_penalty_only_moves_the_weakened_side():
    base, lam0 = N.probs(COMP, _feats(0.05, -0.2), _st(0.0))
    pen, lam1 = N.probs(COMP, _feats(0.05, -0.2), _st(-0.5))
    assert np.isclose(lam0[0], lam1[0]) and lam1[1] < lam0[1]      # only the away XI is weaker than usual
    assert pen["p_home"] > base["p_home"]


def test_fit_learns_a_penalty_from_rows_where_weak_xis_score_less():
    rng = np.random.default_rng(0)
    n = 4000
    fx = rng.normal(0, 0.15, n)
    rows = pd.DataFrame({ADJ[0]: rng.normal(0, 0.2, n), ADJ[1]: rng.normal(0, 0.2, n), XI[0]: fx,
                         XI[1]: rng.uniform(0.4, 1, n), "log_dc": np.log(1.4)})
    rows["goals"] = rng.poisson(1.4 * np.exp(-8 * np.minimum(fx, 0) ** 2))
    st = N.fit(rows)
    assert st["cols"][-1] == N.COL and st["coef"][-1] < 0 and st["xi_q25"] < 0


def test_a_pkn_failure_keeps_pk_and_pkd():
    recs = [{"candidates": {"pK": {"p_home": 0.5}, "pKD": {"p_home": 0.4}}, "xg": {}}]
    K.add_pkn(recs, {})
    assert recs[0]["candidates"] == {"pK": {"p_home": 0.5}, "pKD": {"p_home": 0.4}}
    assert recs[0]["nl_error"].startswith("KeyError")


def test_an_nl_failure_keeps_the_earlier_shadow_candidates():
    out = [{"candidates": {"pES2": {"p_home": 0.5}, "pED": {"p_home": 0.6}}}]
    S.add_nl(out, [{}], {})
    assert out[0]["candidates"] == {"pES2": {"p_home": 0.5}, "pED": {"p_home": 0.6}}
    assert out[0]["nl_error"].startswith("KeyError")
