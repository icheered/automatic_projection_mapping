#!/usr/bin/env bash
# Hotkey: show the projection (or hide it) through the background service
# (`apm service install`). The phone controls the same service.
# Usage: toggle-play.sh [effect]   (default: whatever is selected right now)
set -u
PORT="${APM_PORT:-8443}"
TOKEN=$(cat "$HOME/.config/apm/token" 2>/dev/null) || { echo "no token: is the service installed?" >&2; exit 1; }
if [ $# -gt 0 ]; then BODY="{\"action\":\"toggle\",\"effect\":\"$1\"}"; else BODY='{"action":"toggle"}'; fi

if ! curl -fsSk --max-time 5 -X POST -H 'Content-Type: application/json' -d "$BODY" \
        "https://localhost:$PORT/command?t=$TOKEN" >/dev/null; then
    echo "$(date +%T) toggle: service not reachable on port $PORT" >>/tmp/apm-toggle.log
    command -v notify-send >/dev/null && notify-send "Projection" "Service not running (apm service install)"
    exit 1
fi
