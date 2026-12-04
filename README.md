# TaBet

TaBet forecasts sports results and compares them with the betting market. The odds are a benchmark only; they are never a model input.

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

## The Premier League project in one paragraph

A Dixon-Coles team-strength model plus a second stage that adds opponent-adjusted xG and the starting XI. On 2024-26 the version with confirmed lineups trails closing odds by 0.008 log-loss (the market is hard to beat; the gap is about half that of a results-only model). Since gameweek 10 of 2026-27, forecasts are logged before kickoff and never changed, and every new idea is pre-registered before it is tested. One idea has passed its backtests (score-driven dynamic ratings, "S2", better on two separate test sets) and is being tested live as the model's base in a shadow log, with a decision at the end of 2027-28. A multi-league log (from December 2026) tests the same question in 11 other divisions, on more matches by May 2027 than the Premier League gives by mid-2028, and a nonlinear penalty for much weaker line-ups is tested on records saved just before kickoff. The live model still uses Dixon-Coles until those tests decide. Details, results and limitations are in the [soccer README](<soccer (premier league)/README.md>) and its `docs/`.

## Working on it

```sh
git pull                       # the logger commits to main
cd "soccer (premier league)"
python -m pytest -q
python -m tabet --help
```

Each sport's folder has its own README with setup steps.

## Who built what

From the git history (`git log --format='%an' -- <folder>`). Commits by "github-actions[bot]" are the automated jobs.

| Area | Built by |
| --- | --- |
| Premier League project (`soccer (premier league)/`), the backend (`backend/`, `api/`) and the soccer pages of the site | Abhinav Lenkala |
| Home-page redesign (sport tabs, search, team colours) and the rugby project (`rugby/`, its page) | Sebastian |
| NFL project (`Football/`, its page) and the shared site header and theme | Adarsh |
| NBA project (`basketball/`, its page) | Breno |
