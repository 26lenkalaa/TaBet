# NFL model comparison: the rules, written before the results

This file was committed before `compare.py` was first run on the holdout seasons. Its purpose is
to fix, in advance, how the site's NFL model is chosen, so the choice can't be bent to fit the
results afterwards.

## Variants

All settings are fixed in `model.py` and come from published sources; none is tuned here.

| Variant | Adds to the baseline |
|---|---|
| `baseline` | Nothing: win/loss Elo, 55 home points, update rate 20, 25% offseason pull to 1500. |
| `margin` | Bigger wins move ratings more: FiveThirtyEight's NFL multiplier, `ln(|margin|+1) × 2.2 / (0.001 × winner's pregame gap + 2.2)`. |
| `rest` | Rest difference: 25/7 points per day of extra rest (a full bye week = 25, FiveThirtyEight's bye bonus), capped at 7 days. Missing rest counts as 0 and is flagged. |
| `margin_rest` | Both. |

## Games

- Regular season only, from nflverse `games.csv`.
- Every variant and the market are scored on **identical games**: completed, not tied, with valid
  moneylines on both sides. Seasons 1999–2005 only warm the ratings up (no odds before 2006).
- Each forecast uses only results from earlier days (the whole day is forecast before any of its
  results are used).

## Periods

| Period | Seasons | Use |
|---|---|---|
| Development | 2006–2019 | Choose the candidate. |
| Holdout | 2020–2025 | Confirm it, once. |
| Live | 2026 to date | Reported separately, never used to choose. |
| Prospective | Games logged before kickoff from 2026-12-07 (`results/prospective/`) | The real test, building over time. |

## Scores

- **Log loss** (primary): the average of −ln(chance given to what happened). Punishes confident misses hard.
- **Brier score**: the average squared gap between the chance and the result (1 or 0).
- **Winner accuracy**: share of games where the side given 50% or more won.
- **Uncertainty**: a paired bootstrap of (variant − baseline) mean log loss, resampling whole
  season-weeks (games in the same week share conditions), 2,000 resamples, seed 20261207, 95% interval.

## Decision rule

1. Among `margin`, `rest` and `margin_rest`, take the one with the **lowest development log loss**.
2. Publish it on the site only if, on the **holdout**, its log loss **and** its Brier score are both
   lower than the baseline's. Report the bootstrap interval either way.
3. Otherwise the site keeps `baseline`.
4. The holdout is used for this decision once. A later change of settings needs a new rule and a
   new, untouched evaluation period (the prospective log).
