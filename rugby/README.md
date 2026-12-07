# TaBet Rugby

Men's international rugby union: win, draw and loss chances and a predicted score for every test,
compared with the betting market where odds exist. Shown on the site at `/rugby`.

## How it works

- **Ratings in points** (`model.py`): each national side is rated by how many points better than an
  average international team it is. The expected margin is the rating difference plus 3 points at home
  (none at a World Cup). After each test both ratings move by 0.30 times the surprise, with margins capped
  at 80 points.
- **Chances**: real margins spread around the expected one by 22 points (a Normal), which gives a home
  win, a draw (between −0.5 and +0.5, so rare: under 2%) and an away win.
- **Score**: each side's last 8 games give an expected total, split around the expected margin.
- **Settings**: tuned on the 2022-23 tests (lowest log-loss on a small grid), checked on 2024, which they
  never saw: winner right in 75% of 2024 tests (69% with the first guesses).
- **Backtest** (`build.py`): every past game is replayed in date order; its forecast comes from the
  ratings before the game, is scored (log-loss, Brier, winner, margin error), and only then updates
  the ratings. Sides with fewer than three tests in the data aren't scored.
- **Market**: the last odds read before kickoff, margin removed proportionally, median across
  bookmakers. Odds are a benchmark only; they never go into the model.
- **Match predictor**: `site/data/rugby.json` carries every side's rating and recent scores, so the page
  forecasts any two nations with the same maths as `model.py`.

Only tests between nations count: invitational, second-string and club sides (Barbarians, "A" and "B"
teams, clubs) are filtered out in `build.py`. No line-ups: API-Rugby doesn't provide them.

## Data

**World Rugby** (`worldrugby.py`), the main source: every men's test from 2022 to the end of next year,
results and fixtures, plus the official men's world rankings, from the public feed behind world.rugby's
own fixtures pages (`api.wr-rims-prod.pulselive.com/rugby/v3`). It isn't an advertised API, so it's
used lightly and with the course liaison's agreement: one run a day, about one request every 2 seconds,
finished years read once. Only matches between two nations in World Rugby's rankings are kept. Credited
on the site as "Results, fixtures and rankings: World Rugby".

**API-Rugby** (`fetch.py`), the fallback: [API-Rugby](https://api-sports.io/sports/rugby) free plan
(100 requests a day, seasons 2022 to 2024 only). The key is the repo secret `RUGBY_API_KEY`, used only
for `v1.rugby.api-sports.io`. `build.py` uses it only if World Rugby's file is missing or has fewer than
100 results.

Neither source gives line-ups, and there's no free source of rugby betting odds, so the market comparison
stays empty unless odds are added (`fetch.py` already stores them if the API-Rugby plan allows).

`data/` is written by the workflow and committed: `worldrugby_games.json`, `worldrugby_rankings.json` and
`worldrugby_state.json` (years already complete), plus API-Rugby's `games.json`, `odds.jsonl` (append-only)
and `state.json` (finished or refused seasons, and the season range the plan allows).

## Run it

GitHub: **Actions > Rugby data > Run workflow**. It also runs every day at 07:23 UTC.

| Mode | Requests | What it does |
| --- | --- | --- |
| `fetch` | World Rugby: about 10; API-Rugby: at most `budget` (default 60) | Both downloads (either may fail without stopping the run), then rebuilds `site/data/rugby.json` and commits |
| `probe` | about 15 | Plan and usage, the international competitions and their seasons, which seasons the key can read, and whether odds come back. Commits nothing. |

Locally (key in your shell, never in a file):

    cd rugby
    python worldrugby.py
    python fetch.py probe
    python fetch.py fetch
    python build.py
    python -m unittest discover -s tests -v
