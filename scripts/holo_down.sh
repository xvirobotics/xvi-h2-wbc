#!/usr/bin/env bash
# Stop the holographic stack started by ./h2wbc holo up.
# Does not touch the WBC controller (./h2wbc teleop body / wuji). --keep-cams leaves the camera service up.
# SIGTERM only: the runtime disables Wuji2 hands (fenced stop) on the way out.
# Never SIGKILL blindly; a killed runtime can leave a hand enabled.
set -uo pipefail
LOG_DIR="$HOME/.local/state/xvi-teleop"
for name in h2ctl_up argus_bridge; do
  if [ -f "$LOG_DIR/${name}.pid" ]; then
    pid=$(cat "$LOG_DIR/${name}.pid" 2>/dev/null || true)
    [ -n "$pid" ] && kill -TERM "$pid" 2>/dev/null || true
    rm -f "$LOG_DIR/${name}.pid"
  fi
done
pkill -TERM -f "xvi_teleop.cli.main up" 2>/dev/null || true
pkill -TERM -f "argus_preview_bridge.py" 2>/dev/null || true
for _ in $(seq 1 60); do
  pgrep -f "xvi_teleop.cli.main up" >/dev/null 2>&1 || break
  sleep 0.5
done
if pgrep -f "xvi_teleop.cli.main up" >/dev/null 2>&1; then
  echo "[holo] WARNING: xvi_teleop runtime still running after 30 s (pid $(pgrep -f 'xvi_teleop.cli.main up' | tr '\n' ' '))." >&2
  echo "[holo] Hands may still be enabled. Inspect $LOG_DIR/h2ctl_up.log before taking further action." >&2
  exit 1
fi
grep -E "^\[hands\] .*(STOPPED|LATCHED|DISCONNECTED|did not exit)" "$LOG_DIR/h2ctl_up.log" 2>/dev/null | tail -n 6 || true
grep -q "stopped cleanly" "$LOG_DIR/h2ctl_up.log" 2>/dev/null && echo "[holo] runtime stopped cleanly."
if [ "${1:-}" != "--keep-cams" ]; then
  systemctl --user stop h2-stereo-cams.service 2>/dev/null || true
fi
echo "[holo] Stopped."
