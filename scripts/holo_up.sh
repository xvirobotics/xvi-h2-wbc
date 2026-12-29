#!/usr/bin/env bash
# Start the H2 holographic stack (Argus SHM dual cameras + 2 Hz preview bridge + CPU-isolated xvi_teleop).
# Usage:
#   ./h2wbc holo up safe                     # +-10 deg neck, no hands      (bare-hand gesture mode: then ./h2wbc teleop wuji-holo live)
#   ./h2wbc holo up full                     # -22/+38 pitch, +-70 yaw, 2560x1984/eye GPU stereo @ 32 Mbps
#   ./h2wbc holo up full-fpv                 # -22/+38 pitch, +-70 yaw, 1280x992/eye GPU stereo @ 16 Mbps
#   ./h2wbc holo up mono-fpv                 # -22/+38 pitch, +-70 yaw, 2560x1984 MONO-2D @ 32 Mbps
#   ./h2wbc holo up full --hands-controller  # + Wuji2 continuous controller grasp (controller-grasp mode: then ./h2wbc teleop holo)
#   ./h2wbc holo up hands-only               # Wuji2 controller grasp only, no video/neck (then ./h2wbc teleop hands)
#
# Environment overrides (optional):
#   XVI_ENABLE_GMSL_LOAD=1     Load Unitree GMSL2 carrier kernel modules via sudo/devmem if /dev/video0|1 missing
#                              (OFF by default; only applicable to Unitree H2 Thor GMSL2 carrier boards).
#   WORKBENCH_BIND_HOST=...    Override workbench bind address (default 127.0.0.1; use SSH tunnel for remote access).
#   HANDS_SIDES=left|right|left,right   HANDS_MAX_SPEED=<rad/s>   HANDS_TORQUE_FRACTION=<0..1>
set -euo pipefail
ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "$ROOT"
MODE="${1:-safe}"
HANDS="${2:-}"
case "$MODE" in safe|full|full-fpv|mono-fpv|hands-only) ;; *) echo "usage: $0 {safe|full|full-fpv|mono-fpv|hands-only} [--hands-controller]" >&2; exit 2 ;; esac
case "$HANDS" in ""|--hands-controller) ;; *) echo "usage: $0 {safe|full|full-fpv|mono-fpv|hands-only} [--hands-controller]" >&2; exit 2 ;; esac
[ "$MODE" = hands-only ] && HANDS=--hands-controller
if pgrep -f "xvi_teleop.cli.main up" >/dev/null 2>&1; then
  echo "[holo] an xvi_teleop runtime is still running (maybe still disabling hands); run ./h2wbc holo down first" >&2
  exit 1
fi
CFG="$ROOT/configs/xvi-teleop/teleop.h2-${MODE}.json"
LOG_DIR="$HOME/.local/state/xvi-teleop"
mkdir -p "$LOG_DIR"
PY=/usr/bin/python3
export XVI_WUJI_SESSION_LOCK="$(PYTHONNOUSERSITE=1 $PY runtime/cli/host.py XVI_WUJI_SESSION_LOCK)"
[ -f "$ROOT/host.env" ] && set -a && source "$ROOT/host.env" && set +a
CALIB_PROFILE="$(PYTHONNOUSERSITE=1 $PY runtime/cli/host.py XVI_HOLO_CALIB_PROFILE)"

HANDS_SIDES="${HANDS_SIDES:-left,right}"
case "$HANDS_SIDES" in left|right|left,right|right,left) ;; *) echo "[holo] HANDS_SIDES must be left, right or left,right" >&2; exit 2 ;; esac

RUNCFG="$LOG_DIR/teleop.runtime-${MODE}${HANDS:+-hands}.json"
LSN="$(PYTHONNOUSERSITE=1 $PY runtime/cli/host.py XVI_WUJI_LEFT_SN)"
RSN="$(PYTHONNOUSERSITE=1 $PY runtime/cli/host.py XVI_WUJI_RIGHT_SN)"
if [ "$HANDS" = "--hands-controller" ]; then
  if { [[ "$HANDS_SIDES" == *left* ]] && [ -z "$LSN" ]; } || { [[ "$HANDS_SIDES" == *right* ]] && [ -z "$RSN" ]; }; then
    echo "[holo] XVI_WUJI_LEFT_SN / XVI_WUJI_RIGHT_SN empty; set them in host.env first" >&2
    exit 1
  fi
fi

PYTHONNOUSERSITE=1 $PY - "$CFG" "$RUNCFG" "$HANDS" "$LSN" "$RSN" "$ROOT" "$HANDS_SIDES" "$CALIB_PROFILE" <<'PY'
import json, os, sys
src, dst, hands_flag, lsn, rsn, root, sides, calib = sys.argv[1:]
d = json.load(open(src))
if calib:
    d["video"]["calibration_profile"] = os.path.expanduser(calib)
wb_bind = os.environ.get("WORKBENCH_BIND_HOST", "").strip()
if wb_bind:
    d["workbench"]["bind_host"] = wb_bind
if hands_flag == "--hands-controller":
    d["hands"]["enabled"] = True
    if os.environ.get("HANDS_MAX_SPEED"):
        d["hands"]["max_speed_rad_s"] = float(os.environ["HANDS_MAX_SPEED"])
    if os.environ.get("HANDS_TORQUE_FRACTION"):
        d["hands"]["torque_fraction"] = float(os.environ["HANDS_TORQUE_FRACTION"])
    for side, sn in (("left", lsn), ("right", rsn)):
        on = side in sides.split(",")
        d["hands"][side].update(enabled=on, serial=sn if on else "", bounds_path=f"{root}/runtime/hands/bounds_{side}.json")
json.dump(d, open(dst, "w"), indent=2)
PY
CFG="$RUNCFG"

if [ "$MODE" != hands-only ]; then
  if [ ! -e /dev/video0 ] || [ ! -e /dev/video1 ]; then
    if [ "${XVI_ENABLE_GMSL_LOAD:-0}" = "1" ]; then
      YUSHU_DIR="${XVI_GMSL_DRIVER_DIR:-$HOME/.Unitree/YUSHU_4A_AGTH_G2Y_7.1}"
      if [ -d "$YUSHU_DIR" ]; then
        echo "[holo] XVI_ENABLE_GMSL_LOAD=1: loading GMSL2 modules + restarting nvargus-daemon (sudo)..."
        (
          cd "$YUSHU_DIR"
          sudo busybox devmem 0x810c2810a8 w 0x203000 2>/dev/null || true
          sudo busybox devmem 0x810c2810a0 w 0x203000 2>/dev/null || true
          sudo rmmod sgcam_gmsl2 2>/dev/null || true
          sudo rmmod max96712 2>/dev/null || true
          sleep 1
          sudo insmod ko/max96712.ko
          sudo insmod ko/sgcam-gmsl2.ko enable_3G_0=0,0,0,0 enable_3G_1=0,0,0,0
          sudo insmod ko/pwm-gpio.ko 2>/dev/null || true
          sudo ./boost_clock.sh >/dev/null 2>&1 || true
        )
        sleep 1
        v4l2-ctl -d /dev/video0 -c sensor_mode=0,trig_pin=0x00020007,trig_mode=1 || true
        v4l2-ctl -d /dev/video1 -c sensor_mode=0,trig_pin=0x00020007,trig_mode=1 || true
        sudo systemctl restart nvargus-daemon
        sleep 2
      else
        echo "[holo] ERROR: XVI_ENABLE_GMSL_LOAD=1 set but driver dir not found: $YUSHU_DIR" >&2
        exit 1
      fi
    else
      echo "[holo] WARN: /dev/video0 or /dev/video1 missing. Load your camera driver first (or set XVI_ENABLE_GMSL_LOAD=1 on Unitree H2 Thor GMSL2 boards)." >&2
    fi
  fi

  UNIT_DIR="$HOME/.config/systemd/user"
  UNIT="$UNIT_DIR/h2-stereo-cams.service"
  mkdir -p "$UNIT_DIR"
  sed "s|__REPO_ROOT__|$ROOT|g" "$ROOT/scripts/holo/h2-stereo-cams.service.in" > "$UNIT.tmp"
  if ! cmp -s "$UNIT.tmp" "$UNIT" 2>/dev/null; then
    mv "$UNIT.tmp" "$UNIT"
    systemctl --user daemon-reload
  else
    rm -f "$UNIT.tmp"
  fi
  if ! systemctl --user is-active --quiet h2-stereo-cams.service; then
    systemctl --user start h2-stereo-cams.service
  fi

  for i in $(seq 1 20); do
    [ -S /tmp/h2camL ] && [ -S /tmp/h2camR ] && break
    sleep 0.5
  done
  cam_ok() { timeout 6 gst-launch-1.0 -q shmsrc socket-path=/tmp/h2cam$1 is-live=true num-buffers=3 ! fakesink sync=false >/dev/null 2>&1; }
  for attempt in 1 2; do
    CAM_BAD=""; for s in L R; do cam_ok $s || CAM_BAD="$CAM_BAD $s"; done
    [ -z "$CAM_BAD" ] && break
    if [ "$attempt" = 1 ]; then
      echo "[holo] WARN: camera(s)$CAM_BAD delivered no frames; restarting h2-stereo-cams once" >&2
      systemctl --user restart h2-stereo-cams.service; sleep 6
    fi
  done
  [ -n "$CAM_BAD" ] && echo "[holo] ERROR: camera(s)$CAM_BAD still no frames; that eye will be black (check: journalctl --user -u h2-stereo-cams)" >&2
  "$ROOT/scripts/build_holo_gpu.sh" --if-needed || echo "[holo] WARN: no GPU module; video runs on CPU" >&2
fi

"$ROOT/scripts/holo_down.sh" --keep-cams >/dev/null 2>&1 || true
sleep 0.4

if [ "$MODE" != hands-only ]; then
  nohup taskset -c 10-13 nice -n 10 env PYTHONNOUSERSITE=1 PYTHONPATH="$ROOT/runtime" $PY "$ROOT/scripts/holo/argus_preview_bridge.py" \
    >"$LOG_DIR/argus_bridge.log" 2>&1 &
  echo $! >"$LOG_DIR/argus_bridge.pid"
  sleep 0.6
fi
nohup taskset -c 10-13 nice -n 10 env PYTHONNOUSERSITE=1 PYTHONPATH="$ROOT/runtime" WUJI_TELEMETRY_DISABLE=1 \
  XVI_WUJI_SESSION_LOCK="$XVI_WUJI_SESSION_LOCK" $PY -m xvi_teleop.cli.main up --config "$CFG" \
  >"$LOG_DIR/h2ctl_up.log" 2>&1 &
echo $! >"$LOG_DIR/h2ctl_up.pid"

for i in $(seq 1 30); do
  if curl -sf http://127.0.0.1:26880/api/state >/dev/null 2>&1; then
    echo "[holo] READY ($MODE${HANDS:+ $HANDS sides=$HANDS_SIDES} -> $CFG; root $ROOT)"
    HOST_IPS=$(hostname -I | tr " " "\n" | grep -E "^[0-9]+\." | grep -v -E "^(127\.|192\.168\.123\.|192\.168\.124\.)" | tr "\n" " " | sed "s/ $//")
    HOST_IP="${HOST_IPS:-<robot-wifi-ip>}"
    WB_HOST="${WORKBENCH_BIND_HOST:-127.0.0.1}"
    case "$MODE" in
      full-fpv) EYE_LABEL="1280x992/eye stereo @ 30fps 16Mbps" ;;
      mono-fpv) EYE_LABEL="2560x1984 MONO-2D (left eye) @ 30fps 32Mbps" ;;
      *) EYE_LABEL="2560x1984/eye stereo @ 30fps 32Mbps" ;;
    esac
    echo "  Stereo Video TCP     : ${HOST_IP} port 26706 (HEVC $EYE_LABEL)"
    echo "  VIS Workbench Web UI : http://${WB_HOST}:26880 (localhost by default; use ssh -L 26880:127.0.0.1:26880 for remote)"
    if [ "$MODE" = hands-only ]; then echo "  Next: ./h2wbc teleop hands  (grip=index, trigger=middle/ring/pinky; neck stays on policy)"
    elif [ -n "$HANDS" ]; then echo "  Next: ./h2wbc teleop holo   (grip=index, trigger=middle/ring/pinky)"
    else echo "  Next: ./h2wbc teleop holo  or  ./h2wbc teleop wuji-holo live"; fi
    exit 0
  fi
  sleep 0.4
done
echo "[holo] ERROR: Workbench did not respond on :26880" >&2
tail -n 30 "$LOG_DIR/h2ctl_up.log" "$LOG_DIR/argus_bridge.log" >&2 || true
exit 1
