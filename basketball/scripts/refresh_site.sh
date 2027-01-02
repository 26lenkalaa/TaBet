#!/usr/bin/env bash
# Refreshes the NBA page's data from this Mac and pushes it to main (which the site deploys from).
#
# Why here and not on GitHub: NBA.com does not answer GitHub's servers, so the game results and the
# schedule have to be downloaded from a home connection. The "Basketball site data" workflow then uses
# what this script commits to refresh the odds and over/under picks before tip-off.
#
# Everything lives in ~/.tabet-nba (set TABET_HOME to move it), outside Documents: macOS does not let
# scheduled background jobs into Documents, Desktop or Downloads. install_daily_refresh.sh sets it up:
#
#   ~/.tabet-nba/TaBet/          its own clone of the repository, reset to the latest main on every run
#   ~/.tabet-nba/venv/           its own Python with basketball/requirements.txt
#   ~/.tabet-nba/.env            a copy of basketball/.env (SUPABASE_URL, SUPABASE_SECRET_KEY), readable by you only
#   ~/.tabet-nba/refresh_site.sh this script
#
# Your own clone of the repository, its branches and unfinished work are never touched.
#
#   ~/.tabet-nba/refresh_site.sh             # download, rebuild, commit and push to main
#   ~/.tabet-nba/refresh_site.sh --no-push   # everything except the commit and push (a dry run)
set -euo pipefail

PUSH=1
[[ "${1:-}" == "--no-push" ]] && PUSH=0

HOME_DIR="${TABET_HOME:-$HOME/.tabet-nba}"
CLONE="$HOME_DIR/TaBet"
PYTHON="$HOME_DIR/venv/bin/python3"
REPO_URL="${TABET_REPO_URL:-https://github.com/26lenkalaa/TaBet.git}"
log() { echo "[$(date '+%Y-%m-%d %H:%M:%S')] $*"; }

for need in "$HOME_DIR/.env" "$PYTHON"; do
  if [[ ! -e "$need" ]]; then
    echo "Missing $need: run basketball/scripts/install_daily_refresh.sh from the repository first." >&2
    exit 1
  fi
done

# 1. Its own clone, at the latest main.
if [[ ! -d "$CLONE/.git" ]]; then
  log "Cloning $REPO_URL into $CLONE"
  git clone --quiet "$REPO_URL" "$CLONE"
fi
cd "$CLONE"
git fetch --quiet origin main
git checkout --quiet --detach origin/main
git reset --quiet --hard origin/main          # this clone belongs to the script: start from main every run
ln -sf "$HOME_DIR/.env" basketball/.env
# Keep the Python packages in step with main's requirements.
if ! cmp -s basketball/requirements.txt "$HOME_DIR/requirements.installed"; then
  log "Installing the Python packages"
  "$PYTHON" -m pip install --quiet -r basketball/requirements.txt
  cp basketball/requirements.txt "$HOME_DIR/requirements.installed"
fi

# 2. Download from NBA.com, rebuild, export.
season="$(cd basketball && "$PYTHON" -c 'from src.ingest.fetch_games import current_season; print(current_season())')"
log "Downloading $season games from NBA.com"
"$PYTHON" basketball/src/ingest/fetch_games.py --first "$season" --last "$season"
log "Downloading the schedule"
"$PYTHON" basketball/src/ingest/fetch_schedule.py
cp basketball/data/raw/schedule.csv basketball/data/processed/schedule.csv   # committed for the GitHub job
"$PYTHON" basketball/src/clean.py --update
"$PYTHON" basketball/src/db.py
v4_files=()
if [[ -f basketball/src/build_availability.py ]]; then   # the availability model (v4), once it is on main
  log "Downloading player logs and building the availability files"
  # earlier seasons once (the clone's raw folder is ignored by git, so it survives the daily reset),
  # the current season every run
  "$PYTHON" basketball/src/ingest/fetch_player_logs.py
  "$PYTHON" basketball/src/build_availability.py
  v4_files=(basketball/data/processed/missing_players.csv basketball/data/processed/player_forms.json)
fi
"$PYTHON" basketball/src/ingest/fetch_live_odds.py --from-bucket
"$PYTHON" basketball/src/export_site.py --sync-picks --schedule basketball/data/processed/schedule.csv
page_files=()
if [[ -f basketball/src/paper_bets.py ]]; then   # the How it works page, once it is on main
  log "Updating the paper bets (this season at our saved prices)"
  "$PYTHON" basketball/src/paper_bets.py
  page_files=(site/data/basketball-paper.json)
fi

# 3. Commit and push to main.
git add basketball/data/processed/games.csv basketball/data/processed/schedule.csv site/data/basketball.json \
  ${v4_files[@]+"${v4_files[@]}"} ${page_files[@]+"${page_files[@]}"}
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
