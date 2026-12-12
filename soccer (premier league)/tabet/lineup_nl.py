"""Amendment A15 (docs/PROSPECTIVE_PROTOCOL.md): a nonlinear penalty for a much weaker XI (LM2-C1).

f_xi_neg2 = min(f_xi_position, 0)^2 is added to the live XI stage (adjusted xG + XI features, L2 = 100, live
D0 base), refitted at every run on the live training rows. Used for pKN (kickoff records, primary) and pEN
(24-hour shadow records, secondary). Callers wrap everything in their own handlers (nl_error).
"""
from __future__ import annotations

import numpy as np
import pandas as pd

COL = "f_xi_neg2"
SIDES = (("H", "home"), ("A", "away"))


def neg2(f_xi) -> float:
    return min(float(f_xi), 0.0) ** 2


def fit(rows: pd.DataFrame) -> dict:
    """The live XI stage plus f_xi_neg2, on the live D0 offset. Returns coefficients, mean, sd, cols, l2 and the
    training rows' 25th percentile of f_xi_position (for A15's secondary subgroup)."""
    from .forecast import ADJ, STAGE2_L2_XI, XI
    from .shadow import stage2
    tr = rows.copy()
    fx = tr["f_xi_position"].astype(float)
    tr[COL] = np.minimum(fx, 0.0) ** 2
    st = stage2(tr, tr["log_dc"].to_numpy(), ADJ + XI + [COL], STAGE2_L2_XI, fill=True)
    return {**st, "cols": ADJ + XI + [COL], "l2": STAGE2_L2_XI, "xi_q25": float(fx.quantile(0.25))}


def probs(components: dict, xi_features: dict, st: dict) -> tuple[dict, list[float]]:
    """H/D/A for one record and one XI (xi_features = {"H": {...}, "A": {...}}), on the record's D0 rates."""
    from .shadow import _hda, _mult
    lam = []
    for k, side in SIDES:
        f = xi_features[k]
        bl = f["f_backline_opp"] if f["f_backline_opp"] is not None else st["mean"][3]
        x = components[f"xgadj_{side}"] + [f["f_xi_position"], bl, neg2(f["f_xi_position"])]
        lam.append(components[f"dc_rate_{side}"] * _mult(st, x))
    return _hda(lam[0], lam[1], components["rho"]), [float(v) for v in lam]
