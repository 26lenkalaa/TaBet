# TaBet NFL

This module forecasts NFL regular-season winners before kickoff with Elo ratings (margin of victory,
home field and rest), saves each forecast before the game, and compares the model with historical
moneylines. It needs Python 3.10+ and no third-party packages. The site pages are
`site/football.html` (Forecasts), `site/football-matches.html` (Matches) and
`site/football-how.html` (How it works).

## Run it

From the TaBet repo root, in Bash or Git Bash:

```sh
python Football/refresh.py 2024 2025 2026            # download nflverse games.csv, rebuild site/data/football.json
python Football/compare.py                            # the model comparison (results/comparison.json)
python Football/prospective.py --dry-run              # which games would be saved before kickoff right now
python Football/cli.py predict KC BAL 2026-12-13 --season 2026
python Football/cli.py backtest 2025 --output Football/results/2025.csv
(cd Football && python -m unittest discover -s tests -v)
python -m http.server 8000 --bind 127.0.0.1 --directory site   # then open /football.html
```

`refresh.py --log` also saves forecasts for games kicking off in the next 12 hours (the scheduled
workflow uses it). `--offline` reuses `Football/res/games.csv`; `--as-of YYYY-MM-DD` rebuilds a past
snapshot. A failed download or export leaves the previous files in place.

## Files

| File | What it does |
| --- | --- |
| `data.py` | Reads nflverse `games.csv`: completed games (`load_games`) and fixtures (`load_fixtures`), with rest days, quarterbacks and kickoff times. Playoffs are skipped. |
| `model.py` | Elo with four variants (`baseline`, `margin`, `rest`, `margin_rest`). `SITE_VARIANT` is the one the site publishes. `breakdown()` returns every term of a forecast. |
| `backtest.py` | Replays a season with whole-day cutoffs; Brier, log loss and accuracy against the market on the same games. |
| `compare.py` | All variants and the market on identical games, by period, with bootstrap intervals; applies the decision rule in `docs/MODEL_COMPARISON.md`. |
| `prospective.py` | The pregame log, `results/prospective/log.jsonl`: append-only, one line per game and model version, saved in the 12 hours before kickoff. |
| `qb.py` | Expected starters judged against each team's usual starter (most starts that season; last season's count too for the first 3 games). Flags backups and new starters, and a usual starter's return. Shown on the site only; not a forecast input. |
| `export_site.py` | Builds `site/data/football.json`: forecasts with their breakdown and the baseline's chance, results, ratings, the comparison and the logged record with results attached. |
| `refresh.py` | Download, optionally log, then export. |

## How the model works

Teams start at 1500. A forecast's gap is home rating − away rating + 55 (home field, 0 at a neutral
site) + rest (25/7 points per day of extra rest, capped at 7 days; 0 and flagged if missing). The
home win chance is `1 / (1 + 10^(−gap/400))`. After a game, both ratings move by
`20 × margin factor × (result − chance)`, where the margin factor is FiveThirtyEight's
`ln(|margin|+1) × 2.2 / (0.001 × winner's pregame gap + 2.2)`. Between seasons every rating moves 25%
back to 1500. All settings come from published sources and were fixed before any comparison.

Each day's games are forecast before any of that day's results are used. Ties count as half a win for
the update; the chances shown are conditional on no tie, and ties and games without valid prices
are left out of every score. Moneylines are converted from American odds and normalised; they never
enter the model.

## Choosing the model

`docs/MODEL_COMPARISON.md` sets the periods (development 2006–2019, holdout 2020–2025, live 2026)
and the decision rule; it was committed before the holdout was evaluated. Result on 2026-12-07
(log loss, lower is better, identical games):

| | Development | Holdout | Live 2026 |
| --- | --- | --- | --- |
| baseline | 0.6393 | 0.6502 | 0.6381 |
| margin_rest (on the site) | 0.6261 | 0.6418 | 0.6148 |
| market | 0.6091 | 0.6076 | 0.6136 |

Almost all of the gain is the margin of victory; rest alone is within noise. The market is still
ahead. In games where a team started someone other than its usual quarterback (2020–2025, 772 games) the
gap to the market is 0.048 log loss, against 0.017 when both teams had their usual starter, which makes
quarterbacks the next candidate. A new setting needs a new rule and an untouched
period: the prospective log.

## Saved before kickoff

Since 2026-12-07 each game's forecast is appended to `results/prospective/log.jsonl` with the save
time, kickoff, latest result used, model version and settings, probabilities, the breakdown (rest
inputs and missing-data flags), expected quarterbacks and the source file's hash. Lines are never
edited; results are joined in by `export_site.py`. The game panel on the site shows the saved line.

The **NFL forecasts (log before kickoff)** workflow (`.github/workflows/nfl-prospective.yml`) runs
every 3 hours: tests, download, log, rebuild, and commit to `main` if anything changed. If a run fails,
nothing is committed and the run summary shows why. A game no run reaches before kickoff is never
logged afterwards. The manual **Refresh NFL snapshot** workflow still builds an artifact for review.

## Not done yet

- Quarterback adjustment: starters are shown and flagged, but don't change the forecast. A rating
  adjustment needs a per-player value from earlier games only, a rule for new starters, and a check
  that it doesn't double-count what team Elo already knows.
- Weather (needs historical forecasts, not recorded conditions), travel, other injuries.
- Betting returns: only meaningful once the prospective log has enough games and timestamped prices.
- The shared database/API: NFL still uses static JSON.
