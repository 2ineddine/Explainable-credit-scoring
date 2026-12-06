#!/usr/bin/env bash
# Launch the live training dashboard and open it in the browser.
#
#   ./run.sh              start (or reopen) the dashboard on http://127.0.0.1:8050
#   ./run.sh 9000         same, on another port
#   ./run.sh stop         stop the dashboard (add a port if not 8050)
#
# The dashboard only displays a run. To start the pipeline itself: make run
# Set NO_BROWSER=1 to start the server without opening a browser.

set -euo pipefail

# --------------------------------------------------------------------------- #
# 0. Arguments and paths
# --------------------------------------------------------------------------- #
ACTION="start"
if [[ "${1:-}" == "stop" ]]; then
  ACTION="stop"
  shift
fi
PORT="${1:-8050}"
URL="http://127.0.0.1:${PORT}"

# Work from the project folder, wherever the script is called from
cd "$(dirname "$(readlink -f "$0")")"
PYTHON=".venv/bin/python"
SERVER_PATTERN="[c]redit_scoring.dashboard --port ${PORT}"  # [c] keeps pkill from matching itself

dashboard_is_up() {
  curl -s --max-time 2 "$URL" | grep -q "training monitor"
}

# --------------------------------------------------------------------------- #
# 1. Stop
# --------------------------------------------------------------------------- #
if [[ "$ACTION" == "stop" ]]; then
  if pkill -f "$SERVER_PATTERN"; then
    echo "Dashboard on port ${PORT} stopped."
  else
    echo "No dashboard running on port ${PORT}."
  fi
  exit 0
fi

# --------------------------------------------------------------------------- #
# 2. Start the server, unless it already runs
# --------------------------------------------------------------------------- #
if [[ ! -x "$PYTHON" ]]; then
  echo "No virtualenv found: run 'make setup' first." >&2
  exit 1
fi
mkdir -p logs

if dashboard_is_up; then
  echo "Dashboard already running."
else
  echo "Starting the dashboard..."
  # Detached: the server keeps running after this terminal closes
  setsid nohup "$PYTHON" -m credit_scoring.dashboard --port "$PORT" > logs/dashboard.log 2>&1 < /dev/null &

  # Wait up to 10 s for it to answer
  for _ in $(seq 1 20); do
    dashboard_is_up && break
    sleep 0.5
  done
  if ! dashboard_is_up; then
    echo "The dashboard did not start. Last lines of logs/dashboard.log:" >&2
    tail -n 20 logs/dashboard.log >&2
    exit 1
  fi
fi

# --------------------------------------------------------------------------- #
# 3. Open it
# --------------------------------------------------------------------------- #
echo "Dashboard: ${URL}"
if [[ "${NO_BROWSER:-0}" != "1" ]]; then
  if command -v xdg-open > /dev/null; then
    xdg-open "$URL" > /dev/null 2>&1 &
  elif command -v open > /dev/null; then  # macOS
    open "$URL"
  fi
fi
echo "Stop it with: ./run.sh stop${1:+ $PORT}"
