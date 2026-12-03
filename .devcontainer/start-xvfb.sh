#!/usr/bin/env bash
# Starts the virtual X display PyVista/VTK render on (DISPLAY=:99, set in devcontainer.json).
# Run from postStartCommand (every start, including resuming a stopped codespace) AND from
# postAttachCommand, so a display that failed to start or died is brought back on the next
# attach. Safe to run by hand from any directory: `bash /workspaces/*/.devcontainer/start-xvfb.sh`.
#
# If Xvfb is down anyway, VTK falls back to software OSMesa rendering (libosmesa6 in apt.txt),
# so plots still render -- this script only keeps the faster X path available.
set -u

display_up() { [ -S /tmp/.X11-unix/X99 ]; }  # Xvfb creates this socket once it accepts clients

if pgrep -x Xvfb >/dev/null && display_up; then
    exit 0
fi
pkill -x Xvfb 2>/dev/null
# A stopped codespace can leave a stale lock behind, which makes Xvfb refuse to start.
rm -f /tmp/.X99-lock /tmp/.X11-unix/X99
setsid nohup Xvfb :99 -screen 0 1920x1080x24 -nolisten tcp >/tmp/xvfb.log 2>&1 < /dev/null &

for _ in $(seq 20); do
    if display_up; then
        echo "start-xvfb: Xvfb running on :99"
        exit 0
    fi
    sleep 0.5
done
echo "start-xvfb: WARNING: Xvfb did not come up on :99; VTK will use OSMesa. Log:" >&2
cat /tmp/xvfb.log >&2
exit 0  # never fail the codespace start over this
