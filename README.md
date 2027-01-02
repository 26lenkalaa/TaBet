# TaBet

TaBet is a team project that forecasts four sports (NFL, NBA, international rugby and the Premier League) and compares the forecasts with the betting market. The odds are a benchmark only; they are never a model input.

Website: https://ta-bet-ml-model-edition.vercel.app

## The website

Plain HTML, CSS and JavaScript in `site/`, deployed by Vercel from `main`. Each sport writes its own data files to `site/data/`.

| Page | What it shows |
| --- | --- |
| [Pitch](https://ta-bet-ml-model-edition.vercel.app/) (`index.html`) | The home page, with an arcade intro |
| [Matches](https://ta-bet-ml-model-edition.vercel.app/matches.html) | Every Premier League match since 2022-23: TaBet's forecasts next to the market, predicted vs actual lineups, live scores, and a minute-by-minute timeline of goals (with assists) and cards |
| [Notebook](https://ta-bet-ml-model-edition.vercel.app/notebook.html) | How the Premier League model works, in plain words, plus paper betting (imaginary money): click through eight betting methods, from backing our favourite to quarter Kelly, on this season and earlier ones |
| [Research](https://ta-bet-ml-model-edition.vercel.app/research.html) | The gap to the market over time and by season, calibration, promoted teams, the live test, and every pre-registered experiment with its 95% interval |
| [NFL](https://ta-bet-ml-model-edition.vercel.app/football.html) | NFL match explorer |
| [NBA](https://ta-bet-ml-model-edition.vercel.app/basketball.html) | NBA forecasts adjusted for rest, travel and injuries, next to the market; over/under picks; a rotating "Next up" card for the next 3 days with a tip-off countdown; and a game panel with the NBA's official injury report and box scores |
| [Rugby](https://ta-bet-ml-model-edition.vercel.app/rugby) | International rugby: a match predictor for any two nations (chances and a predicted score), team rankings, the backtest, calibration and insights |

## Folders

| Folder | What's in it |
| --- | --- |
| [`soccer (premier league)/`](<soccer (premier league)/>) | Premier League home/draw/away forecasts: the model (`tabet/`), data, results, the live forecast log, tests and docs. Start with its [README](<soccer (premier league)/README.md>). |
| [`Football/`](Football/) | NFL pregame Elo forecasts and moneyline backtests. Start with its [README](Football/README.md). |
| [`basketball/`](basketball/) | NBA pregame forecasts (four models; the default accounts for injuries), over/under picks, the data and odds pipelines and the site's NBA data (`src/`), and the daily refresh scripts (`scripts/`). |
| [`rugby/`](rugby/) | International rugby: margin-based team ratings, a walk-forward backtest and the site's rugby data, from World Rugby (API-Rugby as a fallback). Start with its [README](rugby/README.md). |
| [`backend/`](backend/) | The API (Express on Vercel, `/api/*`) and its Supabase database, shared by every sport. See its [README](backend/README.md). |
| [`site/`](site/) | The shared website (above). |

Also at the top level: `api/index.mjs` (the Vercel entry point for the backend's Express app) and `vercel.json` (deploys `site/` and `/api`).

## What runs automatically

| Workflow (`.github/workflows/`) | When | What it does |
| --- | --- | --- |
| `prospective.yml` | every 30 minutes (cron-job.org; GitHub's schedule every 2 hours as a backup) | Premier League logger: saves forecasts 24–32 h before kickoff and again with confirmed lineups just before kickoff, archives market odds, refreshes the site's data, emails the weekly digest, and logs the multi-league S2 shadow records (11 other divisions). It opens a GitHub issue at once if a run fails while a match is inside its logging window, or if a match is missed. It commits to `main`, so **pull before you start work**. |
| `api-football.yml` | 06:17 and 22:47 UTC | Collects multi-league match data from API-Football into the private database (training only), and the Premier League match events shown on the Matches page. |
| `ci.yml` | every push and pull request | Tests for each project. |
| `basketball-odds.yml` | 15:41, 19:41, 22:41 and 00:11 UTC | NBA: saves the lines on offer (The Odds API) to the private bucket, for display next to the model. |
| `basketball-site.yml` | 23:17 UTC daily | NBA: rebuilds the forecasts from the committed games with the latest odds and injury report, saves the over/under picks to a private ledger, and commits `site/data/basketball.json`. |
| `rugby-data.yml` | 07:23 UTC daily | Rugby: reads results, fixtures and rankings from World Rugby (API-Rugby's free plan as a fallback), rebuilds `site/data/rugby.json` and commits it. |
| `delete-my-merged-branches.yml` | when a pull request merges | Deletes the merged branch, only for the repo owner's own branches. |

NBA.com doesn't answer GitHub's servers, so the NBA's game results, schedule and player game logs are downloaded
on a Mac instead: `basketball/scripts/refresh_site.sh` runs daily at 10:00 (launchd, set up by
`basketball/scripts/install_daily_refresh.sh`) and commits them to `main` along with the site data.

## Where data lives

- **In git:** the forecast logs (`soccer (premier league)/results/prospective/`, append-only), results, and the site's data files.
- **In Supabase (private):** raw odds, API-Football responses, transfer pages and other bulky or licensed data, in private storage buckets; a read copy of the season data for the API; the newsletter list. Keys live only in GitHub secrets and local `.env` files, never in git.

## The four projects

Each sport is its own project, with its own model, data and tests, sharing one website and one backend.
They follow the same ground rules:
- forecasts use only information available before the game;
- the betting market is a benchmark, never a model input;
- each model is scored on games it hadn't seen.

None of the four beats the market yet, and each says so on its page.

**NFL** (`Football/`):
- **Model:** forecasts regular-season winners with Elo ratings and a home-field adjustment, from nflverse
  game data. It uses fixed starter settings, not tuned ones.
- **Backtest:** each date is predicted before any of its results are used, so nothing leaks.
- **Result:** on the 2025 regular season (271 games), Elo scored a Brier score of 0.2295 against the moneylines' 0.2121
  (lower is better). One season, so no claim of an edge.
- **Site:** the NFL page shows upcoming forecasts and each season's track record against the market,
  filterable by team.
- **Code:** pure Python with no third-party packages, plus unit tests.

**NBA** (`basketball/`):
- **Models,** built in stages and each graded against the betting market in a backtest:
  - Elo (v1);
  - efficiency ratings (v2): offense, defense and pace per 100 possessions;
  - a situational model (v3) that adds rest, back-to-backs and travel;
  - an availability model (v4, the default) that adds who is missing. Each player's value comes from his
    recent box scores (Game Score, split into offense and defense, measured against a bench player). How many
    points a missing player costs is learned from earlier seasons only. For upcoming games, the NBA's
    official injury report says who is out.
- **v4 against v3** (9,226 games since 2019-20): Brier score 0.2181 → 0.2151 and margin error 10.96 → 10.86
  points. On the 15% of games with the biggest absences, Brier 0.2272 → 0.2133. v4 beats v3 in every
  complete season, but still trails the market (0.2147 against 0.2098 on the 8,905 games with odds).
- **Result:** on 2025-26 (1,316 games), the model scored a Brier score of 0.2048 against the market's 0.1999.
  Its over/under picks hit 670 of 1,306 (51.3%), short of the about 52.4% needed to break even.
- **Engineering:**
  - fetchers for games, schedules (with tip-off times), player game logs and odds, and data cleaning with tests;
  - a SQLite database, and a FastAPI app (`/games`, `/predict`, `/backtest/summary`, `/odds/latest`);
  - live lines from The Odds API saved four times a day to a private bucket. Only the picks are published;
    the lines and the chance of the over stay in a private ledger that grades each pick after the game;
  - a daily refresh on a Mac for the NBA.com data, and an evening GitHub job for the odds and picks;
  - `/api/live/nba` in the shared backend, which reads the NBA's official injury report (a PDF updated every
    15 minutes).
- **Site:** the NBA page shows forecasts next to the market, with each margin split into ratings, home
  court, rest and travel, and injuries; over/under picks; a rotating "Next up" card with a tip-off countdown
  and a "your call" pick; and a game panel with the injury report, box scores and who didn't play.

**Rugby** (`rugby/`):
- **Model:** men's international rugby union from API-Rugby. Each nation has a points rating that moves after
  every test. That gives win, draw and loss chances and a predicted score.
- **Tuning:** settings were tuned on 2022-23 and checked on 2024, which they never saw (75% of 2024 winners right).
- **Result:** across the 303 scored tests from 2022-24, it picked the winner 72% of the time (log-loss 0.605),
  with an average error of 15 points on the margin. The market comparison has no games with odds yet.
- **Site:** the rugby page has a match predictor for any two nations, rankings, the backtest and a
  calibration chart, refreshed daily by its own workflow.

**Premier League** (`soccer (premier league)/`):
- **Model:** Dixon-Coles team ratings, plus opponent-adjusted xG, plus the starting XI. The XI comes from
  Fantasy Football Scout and RotoWire the day before, and the confirmed XI just before kickoff.
- **Result:** on 2024-26 (760 matches), the lineup version trails Pinnacle's closing odds by 0.008 log-loss,
  about half the gap of a results-only model. On the half of matches where the price barely moves, it is
  level with the closing odds (2022-26).
- **Research:**
  - 15 model designs and more than 15 feature ideas were tested, each pre-registered, with a data ledger
    so test seasons aren't reused.
  - Most ideas failed and are reported with their numbers.
  - One model, score-driven ratings ("S2"), passed two tests and is on live trial.
- **Live record:** since gameweek 10 of 2026-27, a GitHub Actions logger runs every 30 minutes.
  - It saves forecasts 24 hours before kickoff and again with confirmed lineups, into append-only logs.
  - It archives the market's odds at the same moment, and opens an issue if a run fails or a match is missed.
  - It also logs S2 across 11 other European divisions.
- **Site:** live scores on the home page, a plain-language notebook, a research page with every test and
  its 95% interval, two paper-betting trackers and a weekly email digest.
- **Engineering:** about 290 tests, and the shared backend (Express and Supabase) that serves the season data.
- More detail is in its [README](<soccer (premier league)/README.md>).

## Working on it

```sh
git pull                                         # the logging jobs commit to main
cd Football && python -m unittest discover -s tests -v                # NFL
cd basketball && pip install -r requirements.txt && python -m pytest -q   # NBA
cd rugby && python -m unittest discover -s tests -v                   # rugby
cd "soccer (premier league)" && python -m pytest -q                   # Premier League
npm ci && npm test --workspace backend                                # the shared backend
```

Run each line from the repository root. Each sport's folder has its own README or docstrings with its
setup steps. CI (`ci.yml`) runs the NFL, rugby, Premier League and backend tests on every push and pull request.

## The team

Who built what, from the git history (`git log --format='%an' -- <folder>`) and the merged pull requests.
Commits by "github-actions[bot]" are the automated jobs.

- **Adarsh Yhenishetty: NFL.**
  - The NFL project: data loading and validation, the Elo model, the leak-free moneyline backtest and the
    command-line tool.
  - The NFL page's first version and its data export.
  - The first shared site header and theme.
- **Breno Moraes: NBA.** The basketball project end to end, built since mid-November 2026:
  - fetchers for games, schedules, player game logs and odds, and data cleaning;
  - the SQLite database and the FastAPI app;
  - four models (Elo, efficiency ratings, situational, and availability with injuries) and their market backtests;
  - scheduled live odds, over/under picks with a private ledger, and the daily data refresh on a Mac;
  - the NBA injury-report endpoint in the shared backend (`/api/live/nba`);
  - the NBA page's game panel and rotating "Next up" card.
- **Sebastian: rugby and site design.**
  - **Rugby:** the API-Rugby data probe and download, the ratings model with its tuning and held-out check,
    the backtest, the daily workflow, and the rugby page with its match predictor.
  - **Shared design:** the redesigned home page (sport tabs, search, team colours) and the shared
    design system used by every page (`site.css`, `shell.js`).
  - **Matches page redesign:** a finder by season, team and gameweek, and views that switch from upcoming to
    live to full time.
  - **Page rebuilds and restyling:** rebuilt the NFL and NBA pages (team-coloured game cards, upcoming
    games, track record against the market), and restyled the Research and How it works pages.
- **Abhinav Lenkala: Premier League and shared infrastructure.**
  - The Premier League project: the models, the data pipeline, the pre-registered experiments, the live
    logger with its odds archive, the paper-betting trackers and the weekly digest.
  - The shared backend (`backend/`, `api/`) and its Supabase database.
  - The soccer pages' data and content.
