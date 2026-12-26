#!/usr/bin/env bash
# Sets up the daily NBA data refresh on this Mac and schedules it with launchd (macOS's scheduler).
#
#   basketball/scripts/install_daily_refresh.sh            # every day at 10:00 (your Mac's time)
#   basketball/scripts/install_daily_refresh.sh 14 30      # every day at 14:30
#   basketball/scripts/install_daily_refresh.sh --remove   # stop it (~/.tabet-nba is left; delete it by hand)
#
# Run it from the repository. It copies refresh_site.sh and basketball/.env into ~/.tabet-nba and makes a
# Python environment there: macOS does not let scheduled jobs into Documents, where this repository is.
# Run it again after changing refresh_site.sh or basketball/.env, to copy the new versions.
#
# If the Mac is asleep at that time, launchd runs the job when it wakes; if it is shut down, that day is
# skipped. Output goes to ~/Library/Logs/tabet-nba-refresh.log.
set -euo pipefail

LABEL="com.tabet.nba-refresh"
PLIST="$HOME/Library/LaunchAgents/$LABEL.plist"
LOG="$HOME/Library/Logs/tabet-nba-refresh.log"
HOME_DIR="${TABET_HOME:-$HOME/.tabet-nba}"
REPO="$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)"

launchctl bootout "gui/$(id -u)/$LABEL" 2>/dev/null || true
if [[ "${1:-}" == "--remove" ]]; then
  rm -f "$PLIST"
  echo "Removed the daily NBA refresh. Its files are still in $HOME_DIR."
  exit 0
fi
if [[ ! -f "$REPO/basketball/.env" ]]; then
  echo "Missing $REPO/basketball/.env (copy basketball/.env.example and fill in the Supabase values)." >&2
  exit 1
fi

HOUR="${1:-10}"
MINUTE="${2:-0}"
mkdir -p "$HOME_DIR" "$HOME/Library/LaunchAgents" "$HOME/Library/Logs"
chmod 700 "$HOME_DIR"
install -m 755 "$REPO/basketball/scripts/refresh_site.sh" "$HOME_DIR/refresh_site.sh"
install -m 600 "$REPO/basketball/.env" "$HOME_DIR/.env"
if [[ ! -x "$HOME_DIR/venv/bin/python3" ]]; then
  echo "Creating a Python environment in $HOME_DIR/venv (a minute or two)..."
  python3 -m venv "$HOME_DIR/venv"
  "$HOME_DIR/venv/bin/python3" -m pip install --quiet --upgrade pip
fi
if ! cmp -s "$REPO/basketball/requirements.txt" "$HOME_DIR/requirements.installed"; then
  "$HOME_DIR/venv/bin/python3" -m pip install --quiet -r "$REPO/basketball/requirements.txt"
  cp "$REPO/basketball/requirements.txt" "$HOME_DIR/requirements.installed"
fi

cat > "$PLIST" <<EOF
<?xml version="1.0" encoding="UTF-8"?>
<!DOCTYPE plist PUBLIC "-//Apple//DTD PLIST 1.0//EN" "http://www.apple.com/DTDs/PropertyList-1.0.dtd">
<plist version="1.0">
<dict>
  <key>Label</key><string>$LABEL</string>
  <key>ProgramArguments</key><array><string>/bin/bash</string><string>$HOME_DIR/refresh_site.sh</string></array>
  <key>StartCalendarInterval</key><dict><key>Hour</key><integer>$HOUR</integer><key>Minute</key><integer>$MINUTE</integer></dict>
  <key>EnvironmentVariables</key><dict><key>PATH</key><string>/usr/local/bin:/opt/homebrew/bin:/usr/bin:/bin</string><key>TABET_HOME</key><string>$HOME_DIR</string></dict>
  <key>StandardOutPath</key><string>$LOG</string>
  <key>StandardErrorPath</key><string>$LOG</string>
</dict>
</plist>
EOF
launchctl bootstrap "gui/$(id -u)" "$PLIST"
printf "The NBA data will refresh every day at %02d:%02d. Log: %s\n" "$HOUR" "$MINUTE" "$LOG"
echo "Try it now with:  $HOME_DIR/refresh_site.sh --no-push"
echo "Or run the scheduled job now:  launchctl kickstart gui/$(id -u)/$LABEL; sleep 60; tail $LOG"
