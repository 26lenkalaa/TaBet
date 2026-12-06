#!/usr/bin/env bash
# Runs refresh_site.sh every day on this Mac, with launchd (macOS's built-in scheduler).
#
#   basketball/scripts/install_daily_refresh.sh            # every day at 10:00 (your Mac's time)
#   basketball/scripts/install_daily_refresh.sh 14 30      # every day at 14:30
#   basketball/scripts/install_daily_refresh.sh --remove   # stop it
#
# If the Mac is asleep at that time, launchd runs the job when it wakes; if it is shut down, that day is
# skipped. Output goes to ~/Library/Logs/tabet-nba-refresh.log.
set -euo pipefail

LABEL="com.tabet.nba-refresh"
PLIST="$HOME/Library/LaunchAgents/$LABEL.plist"
LOG="$HOME/Library/Logs/tabet-nba-refresh.log"
SCRIPT="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)/refresh_site.sh"

launchctl bootout "gui/$(id -u)/$LABEL" 2>/dev/null || true
if [[ "${1:-}" == "--remove" ]]; then
  rm -f "$PLIST"
  echo "Removed the daily NBA refresh."
  exit 0
fi

HOUR="${1:-10}"
MINUTE="${2:-0}"
mkdir -p "$HOME/Library/LaunchAgents" "$HOME/Library/Logs"
cat > "$PLIST" <<EOF
<?xml version="1.0" encoding="UTF-8"?>
<!DOCTYPE plist PUBLIC "-//Apple//DTD PLIST 1.0//EN" "http://www.apple.com/DTDs/PropertyList-1.0.dtd">
<plist version="1.0">
<dict>
  <key>Label</key><string>$LABEL</string>
  <key>ProgramArguments</key><array><string>/bin/bash</string><string>$SCRIPT</string></array>
  <key>StartCalendarInterval</key><dict><key>Hour</key><integer>$HOUR</integer><key>Minute</key><integer>$MINUTE</integer></dict>
  <key>EnvironmentVariables</key><dict><key>PATH</key><string>/usr/local/bin:/opt/homebrew/bin:/usr/bin:/bin</string></dict>
  <key>StandardOutPath</key><string>$LOG</string>
  <key>StandardErrorPath</key><string>$LOG</string>
</dict>
</plist>
EOF
launchctl bootstrap "gui/$(id -u)" "$PLIST"
printf "The NBA data will refresh every day at %02d:%02d. Log: %s\n" "$HOUR" "$MINUTE" "$LOG"
echo "Run it now with: launchctl kickstart gui/$(id -u)/$LABEL"
