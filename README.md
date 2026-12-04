# TaBet

TaBet is a team project that forecasts four sports (NFL, NBA, international rugby and the Premier League) and compares the forecasts with the betting market. The odds are a benchmark only; they are never a model input.

Website: https://ta-bet-ml-model-edition.vercel.app

## The website

Plain HTML, CSS and JavaScript in `site/`, deployed by Vercel from `main`. Each sport writes its own data files to `site/data/`.

| Page | What it shows |
| --- | --- |
| [Pitch](https://ta-bet-ml-model-edition.vercel.app/) (`index.html`) | The home page, with an arcade intro |
| [Matches](https://ta-bet-ml-model-edition.vercel.app/matches.html) | Every Premier League match since 2022-23: TaBet's forecasts next to the market, predicted vs actual lineups, live scores, and a minute-by-minute timeline of goals (with assists) and cards |
| [Notebook](https://ta-bet-ml-model-edition.vercel.app/notebook.html) | How the Premier League model works, in plain words, plus two paper-betting trackers (imaginary money): backing our favourite every match, and quarter-Kelly value bets from gameweek 15 |
| [Research](https://ta-bet-ml-model-edition.vercel.app/research.html) | The gap to the market over time and by season, calibration, promoted teams, the live test, and every pre-registered experiment with its 95% interval |
| [NFL](https://ta-bet-ml-model-edition.vercel.app/football.html) | NFL match explorer |
| [NBA](https://ta-bet-ml-model-edition.vercel.app/basketball.html) | NBA pregame forecasts next to the market, over/under picks, and a game panel with the NBA's official injury report |
| [Rugby](https://ta-bet-ml-model-edition.vercel.app/rugby) | International rugby: a match predictor for any two nations (chances and a predicted score), team rankings, the backtest, calibration and insights |

## Folders

| Folder | What's in it |
| --- | --- |
| [`soccer (premier league)/`](<soccer (premier league)/>) | Premier League home/draw/away forecasts: the model (`tabet/`), data, results, the live forecast log, tests and docs. Start with its [README](<soccer (premier league)/README.md>). |
| [`Football/`](Football/) | NFL pregame Elo forecasts and moneyline backtests. Start with its [README](Football/README.md). |
| [`basketball/`](basketball/) | NBA pregame forecasts, over/under picks, the odds pipeline and the site's NBA data (`src/`). |
| [`rugby/`](rugby/) | International rugby: margin-based team ratings, a walk-forward backtest and the site's rugby data, from API-Rugby. Start with its [README](rugby/README.md). |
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
| `basketball-site.yml` | 23:17 UTC daily | NBA: refreshes this season's games, forecasts and over/under picks into `site/data/basketball.json` and commits it. |
| `rugby-data.yml` | 07:23 UTC daily | Rugby: reads new games (API-Rugby, free plan), rebuilds `site/data/rugby.json` and commits it. |
| `delete-my-merged-branches.yml` | when a pull request merges | Deletes the merged branch, only for the repo owner's own branches. |

## Where data lives

- **In git:** the forecast logs (`soccer (premier league)/results/prospective/`, append-only), results, and the site's data files.
- **In Supabase (private):** raw odds, API-Football responses, transfer pages and other bulky or licensed data, in private storage buckets; a read copy of the season data for the API; the newsletter list. Keys live only in GitHub secrets and local `.env` files, never in git.

## The four projects

Each sport is its own project, with its own model, data and tests, sharing one website and one backend.
They follow the same ground rules: forecasts use only information available before kickoff, the betting
market is a benchmark and never a model input, and each model is scored with a walk-forward backtest.

**NFL** (`Football/`). Forecasts regular-season winners with a results-only Elo model and home advantage,
from nflverse game data. A backtest replays each season and compares the model with historical moneylines
on the same games. The site's NFL page lets you browse upcoming forecasts and past backtests, filter by
team and compare with the market. Pure Python, no third-party packages.

**NBA** (`basketball/`). Three models built in stages:
- Elo (v1);
- efficiency ratings (v2);
- a situational model (v3) that adds rest, back-to-backs and travel, now the default.

Each is graded against the betting market in a backtest. The rest of the project:
- a SQLite database of teams, games, odds and predictions, and a FastAPI app (`/games`, `/predict`,
  `/backtest/summary`, `/odds/latest`);
- live lines from The Odds API, saved four times a day;
- over/under picks;
- a daily site refresh;
- a game detail panel showing the NBA's official injury report.

**Rugby** (`rugby/`). Men's international rugby union from API-Rugby. Each nation gets a points rating
that moves after every test. That gives win, draw and loss chances and a predicted score, compared with
the market where odds exist. Tuned on 2022-23 and checked on 2024, which it never saw: it picked the winner in 75% of
tests. The site's rugby page has a match predictor for any two nations, team rankings, the backtest and
calibration, refreshed daily.

**Premier League** (`soccer (premier league)/`). Home/draw/away forecasts for every match, built in layers:
- **The model:** a Dixon-Coles team-strength model, plus opponent-adjusted xG, plus the starting XI.
  - The XI comes from two predicted-lineup sources the day before (Fantasy Football Scout and RotoWire), and the confirmed XI just before kickoff.
  - On 2024-26, the confirmed-lineup version trails Pinnacle's closing odds by about 0.008 log-loss, half the gap of a results-only model. The closing odds are the hardest benchmark in sport forecasting.
- **A live, tamper-proof record:**
  - Since gameweek 10 of 2026-27, a logger on GitHub Actions saves forecasts every 30 minutes: 24 hours before each kickoff, and again with confirmed lineups minutes before it. Records are never edited.
  - It archives the market's odds at the same moment, and alerts by GitHub issue on any failure.
  - Edge-case tests cover late or corrected results and outages.
- **Research run like a study:**
  - Every idea is pre-registered (design committed before the test). Over 20 tests so far, most honestly reported as failures.
  - A data ledger stops any test season being reused.
  - Score-driven dynamic ratings ("S2") passed two separate tests and are now being tested live as the model's base, in the Premier League and across 11 other European divisions.
  - A market-gap study traced where the model loses to the bookmakers: matches where the market's price moves a lot, usually around absences and squad rotation.
- **On the site:**
  - a home page with live scores;
  - a match explorer covering every match since 2022-23, with forecasts, odds, predicted vs actual lineups and goal timelines;
  - a plain-language notebook, and a research page with every test and its 95% interval;
  - two paper-betting trackers;
  - a weekly email digest.
- **Under the hood:** about 290 automated tests, and a shared Express and Supabase backend that serves the season data.

Details are in its [README](<soccer (premier league)/README.md>).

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
  - The NFL project: data loading and validation, the Elo model, the moneyline backtest and the command-line tool.
  - The site's NFL page and its data export.
  - Unified the shared site header and theme across the sports pages.
- **Breno Moraes: NBA.**
  - The basketball project end to end: the game, schedule and odds fetchers, data cleaning and the SQLite database.
  - Three models (Elo, efficiency ratings, situational) and the market backtest.
  - The FastAPI app.
  - Live odds from The Odds API on a schedule, over/under picks, the daily site-data refresh, and the game panel with the NBA's injury report.
- **Sebastian: rugby and site design.**
  - The rugby project: the API-Rugby data probe and download, the ratings model, the backtest, the daily workflow and the rugby page with its match predictor.
  - The home-page redesign (sport tabs, search, team colours).
  - The new Matches page and shared header.
  - The redesign of the Research, How it works, NFL and NBA pages.
- **Abhinav Lenkala: Premier League and shared infrastructure.**
  - The Premier League project: the model, the data pipeline, the pre-registered experiments, and the live forecast logger with its odds archive and weekly digest.
  - The shared backend (`backend/`, `api/`) and its Supabase database.
  - The soccer pages of the site.
