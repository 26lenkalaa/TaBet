#!/usr/bin/env bash
# Refreshes the NBA page's data from this Mac and pushes it to main (which the site deploys from).
#
# Why here and not on GitHub: NBA.com does not answer GitHub's servers, so the game results and the
# schedule have to be downloaded from a home connection. The "Basketball site data" workflow then uses
# what this script commits to refresh the odds and over/under picks before tip-off.
#
# It works in its own copy of main (a git worktree next to this repository, ../TaBet-site-data by
# default), so whatever branch or unfinished work you have open here is never touched.
#
#   basketball/scripts/refresh_site.sh             # download, rebuild, commit and push to main
#   basketball/scripts/refresh_site.sh --no-push   # everything except the commit and push (a dry run)
#   basketball/scripts/install_daily_refresh.sh    # run it every day automatically (see that file)
#
# Needs basketball/.env in this repository (SUPABASE_URL, SUPABASE_SECRET_KEY: the odds and pick ledger
# bucket) and push access to main. Set PYTHON to choose the Python (default: ../.venv/bin/python3 if it
# exists, else python3) and TABET_DATA_DIR to move the worktree.
set -euo pipefail

PUSH=1
[[ "${1:-}" == "--no-push" ]] && PUSH=0

REPO="$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)"
DATA="${TABET_DATA_DIR:-$(dirname "$REPO")/TaBet-site-data}"
if [[ -z "${PYTHON:-}" ]]; then
  if [[ -x "$(dirname "$REPO")/.venv/bin/python3" ]]; then PYTHON="$(dirname "$REPO")/.venv/bin/python3"; else PYTHON=python3; fi
fi
log() { echo "[$(date '+%Y-%m-%d %H:%M:%S')] $*"; }

if [[ ! -f "$REPO/basketball/.env" ]]; then
  echo "Missing $REPO/basketball/.env (copy basketball/.env.example and fill in the Supabase values)." >&2
  exit 1
fi

# 1. A clean copy of the latest main, kept only for this job.
git -C "$REPO" fetch --quiet origin main
if [[ ! -d "$DATA/.git" && ! -f "$DATA/.git" ]]; then
  log "Creating the data worktree at $DATA"
  git -C "$REPO" worktree add --detach "$DATA" origin/main
fi
cd "$DATA"
git checkout --quiet --detach origin/main
git reset --quiet --hard origin/main          # this worktree belongs to the script: start from main every day
ln -sf "$REPO/basketball/.env" basketball/.env

# 2. Download from NBA.com, rebuild, export.
season="$(cd basketball && "$PYTHON" -c 'from src.ingest.fetch_games import current_season; print(current_season())')"
log "Downloading $season games from NBA.com"
"$PYTHON" basketball/src/ingest/fetch_games.py --first "$season" --last "$season"
log "Downloading the schedule"
"$PYTHON" basketball/src/ingest/fetch_schedule.py
cp basketball/data/raw/schedule.csv basketball/data/processed/schedule.csv   # committed for the GitHub job
"$PYTHON" basketball/src/clean.py --update
"$PYTHON" basketball/src/db.py
"$PYTHON" basketball/src/ingest/fetch_live_odds.py --from-bucket
"$PYTHON" basketball/src/export_site.py --sync-picks --schedule basketball/data/processed/schedule.csv

# 3. Commit and push to main.
git add basketball/data/processed/games.csv basketball/data/processed/schedule.csv site/data/basketball.json
if git diff --cached --quiet; then
  log "Nothing changed."
  exit 0
fi
if [[ $PUSH -eq 0 ]]; then
  log "Dry run: these files changed but were not committed:"
  git diff --cached --stat
  git reset --quiet
  exit 0
fi
git commit --quiet -m "Update NBA site data ($(date -u +%Y-%m-%d))"
for attempt in 1 2 3; do
  if git push --quiet origin HEAD:main; then
    log "Pushed to main: $(git log -1 --format='%h %s')"
    exit 0
  fi
  log "main moved on; rebasing (attempt $attempt)"
  git fetch --quiet origin main
  git rebase --quiet -X theirs origin/main     # on a clash, this run's freshly built files win
done
log "Could not push to main after 3 attempts." >&2
exit 1
