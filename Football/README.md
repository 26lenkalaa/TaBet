# TaBet NFL

This module forecasts NFL regular-season winners before kickoff. It uses results-only Elo and compares it with historical moneylines. It needs Python 3.10+ and no third-party packages.

## Run it

From the TaBet repo root, in Bash or Git Bash:

```sh
cd Football
mkdir -p res
curl -fL https://raw.githubusercontent.com/nflverse/nfldata/master/data/games.csv -o res/games.csv
python cli.py predict KC BAL 2025-09-28 --season 2025
python cli.py backtest 2025
python -m unittest discover -s tests -v
```

Use nflverse team codes and an ISO date (`YYYY-MM-DD`). Home team comes first. Use `--neutral` for a neutral-site matchup. January games belong to the previous calendar year's NFL season. The forecast command accepts hypothetical matchups; it does not check the schedule. Its `history_through` field shows the newest result used. If you have a different local CSV, pass `--data PATH` before the subcommand.

## MVP levels

| Level | Files | What works |
| --- | --- | --- |
| 1. Data | `data.py` | Read and validate completed regular-season games; skip playoffs and unplayed games. |
| 2. Prediction | `model.py`, `cli.py` | Estimate home and away win probabilities from Elo and home advantage. |
| 3. Evaluation | `backtest.py` | Replay a season and compare against moneylines on the same games. |
| 4. Site | `export_site.py`, shared site NFL page | Browse scheduled forecasts and season backtests, filter by team and compare with market prices. |

The shared site reads a JSON snapshot. Refresh it from the repo root:

```sh
curl -fL https://raw.githubusercontent.com/nflverse/nfldata/master/data/games.csv -o Football/res/games.csv
python Football/export_site.py 2025 2026
python -m http.server 8000 --directory site
```

If needed, run `mkdir -p Football/res` before downloading. Open
[localhost:8000/football.html](http://localhost:8000/football.html). Commit the
regenerated JSON to update the site on its next normal deployment. The site
does not fetch live results. To reproduce a snapshot, use the same input CSV
and pass `--as-of YYYY-MM-DD`. The snapshot uses only results from dates
strictly before that cutoff; its scheduled list contains fixtures still
unplayed in the input CSV. The current season report is partial. The CLI
remains available for hypothetical matchups.

## How it works

Teams start at 1500. The home team gets a 55-point adjustment unless the game is neutral. Ratings move after each result; between seasons, 25% of the distance from 1500 is removed. These are fixed starter settings, not tuned values. The backtest predicts a whole date before using any of its results, so neither the target game's result nor earlier games on the same date can leak into a prediction.

Elo updates a tie as half a win. The forecast shows two probabilities **conditional on no tie**. The evaluation excludes ties and games without valid prices from **both** scores and keeps them in `results/backtest.csv` with a reason. The moneylines are converted from American odds and normalized to sum to one. They never enter Elo. Lower binary Brier score is better; 0.25 is the score of a constant 50/50 forecast. The CSV source is [nflverse/nfldata](https://github.com/nflverse/nfldata). Audit odds coverage and timestamps before making claims about a specific bookmaker or forecast cutoff.

With the nflverse snapshot used during development, the 2025 regular-season run scored 271 of 272 games: Elo **0.2295**, moneyline **0.2121**. The remaining game was a tie. This is one retrospective run, not evidence of an edge. The source is updated over time, so keep the exact CSV used when comparing experiments.

The site also includes a partial 2026 evaluation. Treat it as a retrospective snapshot. Add spreads, exact scores, or player data only after the winner baseline is stable.


## Ready-to-review checklist

From the repository root (the shared site is now `site/`):

```sh
python Football/refresh.py 2024 2025 2026
python Football/cli.py predict KC BAL 2026-12-06 --season 2026
python Football/cli.py backtest 2025 --output Football/results/2025.csv
python Football/cli.py backtest 2026 --output Football/results/2026.csv
cd Football
python -m unittest discover -s tests -v
cd ..
python -m http.server 8000 --bind 127.0.0.1 --directory site
```

Open http://127.0.0.1:8000/football.html. Select a season, select a team,
check the cards, and try a narrow window. The page shares `site.css`, `sport.css`,
`shell.js`, team badges, and the NFL/NBA renderer with the rest of TaBet.
Track-record tiles follow the selected season, across all teams in that season.
The team filter changes the cards only.

To reproduce an export without downloading again:

```sh
python Football/refresh.py 2024 2025 2026 --offline --as-of 2026-11-30
```

Keep the exact CSV: the export records its SHA-256 hash, source URL, snapshot
cutoff and latest included result. The hash identifies a file; it does not
archive that file. A past cutoff recreates results-only forecasts, but cannot
recreate the provider's historical schedule state or moneyline timestamps.
A failed download leaves the previous CSV intact. A failed export leaves the
previous site snapshot intact. Inspect the printed error before retrying.

GitHub Actions also has a manual **Refresh NFL snapshot** workflow. It tests
the pipeline and uploads the source CSV and generated JSON as an artifact.
Download, review, and commit the JSON to publish through the team's usual PR
process. The workflow does not publish or change main automatically.

### What is finished

- Regular-season CSV validation, franchise aliases and neutral venues.
- Pregame Elo with home advantage and offseason regression.
- Whole-day historical cutoffs; future and same-day results excluded.
- Historical results and scheduled forecasts on the shared website.
- Team/season filters, pagination, mobile styles and empty/error states.
- Matched-game Brier scores and winner accuracy; ties/missing odds counted.
- Data refresh, reproducibility metadata, CSV reports and pipeline tests.

### Acceptance and remaining work

The MVP is ready for team review when the commands above pass and the NFL page
loads in the team's deployed site. This is a completion checklist, not a claim
that the model reaches 90% prediction accuracy.

The 2025 replay scores Elo at 0.2295 Brier vs market 0.2121, on 271 games.
Elo winner accuracy is 62.7% vs market 65.3% on that same sample. Lower Brier
is better: the baseline does not beat the market. Do not advertise an edge.

Before calling this production complete:

1. Review desktop/mobile appearance on the deployed site with teammates.
2. Decide who refreshes the snapshot and how frequently; it is not live data.
3. Verify price timestamps before any pre-kickoff market or profit claims.
4. If NFL needs the shared database/API, agree on its schema and add a converter
   and migration with the backend owner. NFL currently uses static JSON.
5. For model experiments, choose settings on older seasons and evaluate once
   on a later untouched season. Do not tune on an example game that lost.

Player injuries, quarterback adjustments, score/spread predictions, live odds,
in-game forecasts, profit simulation and automatic database sync are future
extensions. A winner-only Elo model cannot supply a justified exact score.
The CSV moneylines are a historical benchmark, not a live bookmaker feed.

### Team review questions

- Is the MVP still regular-season winner prediction only?
- Is static JSON acceptable for NFL, or does the demo require the shared API?
- Who owns snapshot refresh and deployment review?
- Which untouched season will be used for the next model comparison?
- Will price timestamps be verified before testing betting returns?
- Should future work prioritize quarterback availability, margin-aware Elo,
  or prospective logging? Choose one and evaluate it before adding another.
