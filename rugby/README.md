# TaBet Rugby

Men's international rugby union: win, draw and loss chances and a predicted score for every test,
compared with the betting market where odds exist. Shown on the site at `/rugby`.

## How it works

- **Ratings in points** (`model.py`): each nation's rating is an **anchor** from World Rugby's official
  ranking points as they stood before the game (`beta × (points − 60)`), plus an **adjustment** from
  results. The anchor puts all 114 ranked nations on one scale: most teams only play inside their own
  region, and without it a side that beats its neighbours by 50 looked stronger than Fiji or Japan.
  After each test the adjustment moves by `k` times the surprise (the real margin minus the expected
  one, capped at 80), so losing narrowly to a much stronger side costs little and thrashing a much
  weaker one earns little; then it's eased back towards the anchor by `pull`.
- **Chances**: the expected margin is the rating difference plus 3 points at home (none at a World
  Cup); real margins spread around it by `sigma` (a Normal), giving home win, draw and away win.
- **Score**: each side's last 8 games give an expected total, split around the expected margin.
- **Settings, chosen every run** (`build.py`, `tune`): `beta`, `k`, `pull` and `sigma` are picked on a
  small grid by lowest log-loss on every year but the last two, then checked on those two years. The
  check is reported in the build output and on the page. Anchors come from the 1 January ranking
  snapshots (`worldrugby_rankings_history.json`); until those are in, today's rankings stand in, which
  makes the check optimistic, and the page says so.
- **Teams** are matched by World Rugby id, so a renamed side ("Hong Kong" and "Hong Kong China") is one team.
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
