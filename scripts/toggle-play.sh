#!/usr/bin/env bash
# Toggle the projection: start `apm play` on the latest scan, or stop it if running.
# Usage: toggle-play.sh [effect]   (default: neon)
set -u
cd "$(dirname "$(readlink -f "$0")")/.."
export PATH="$HOME/.local/bin:/usr/local/bin:$PATH"
EFFECT="${1:-neon}"
PATTERN="apm play .*--effect $EFFECT"

LOG=/tmp/apm-toggle.log
if pgrep -f "$PATTERN" >/dev/null; then
    echo "$(date +%T) toggle: stopping" >>"$LOG"
    pkill -f "$PATTERN"
    exit 0
fi

SCAN=$(ls -d scans/*/ 2>/dev/null | sort | tail -n1)
SCAN=${SCAN%/}
[ -f "$SCAN/mapping.npz" ] && [ -f "$SCAN/segments.npz" ] || { echo "no complete scan found" >&2; exit 1; }

export XDG_RUNTIME_DIR="${XDG_RUNTIME_DIR:-/run/user/$(id -u)}"
if [ -z "${WAYLAND_DISPLAY:-}" ]; then
    WAYLAND_DISPLAY=$(cd "$XDG_RUNTIME_DIR" && ls wayland-* 2>/dev/null | grep -v '\.lock$' | head -n1)
    export WAYLAND_DISPLAY
fi
echo "$(date +%T) toggle: starting $SCAN (WAYLAND_DISPLAY=$WAYLAND_DISPLAY)" >>"$LOG"
exec uv run apm play "$SCAN/mapping.npz" "$SCAN/segments.npz" --effect "$EFFECT" \
    >>"$LOG" 2>&1
