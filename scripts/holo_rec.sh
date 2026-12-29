#!/usr/bin/env bash
# Record the holographic picture as seen in the headset (left eye, colour-corrected) while holo is running.
#   scripts/holo_rec.sh start | stop | status
# Works with or without a headset connected. Files: ~/holo_recordings (XVI_HOLO_REC_DIR in host.env),
# default 6 Mbps = about 50 MB per minute. host.env can set XVI_HOLO_REC_EYES=left|right|both and
# XVI_HOLO_REC_MBPS. Never touches the hands or the WBC controller.
set -euo pipefail
STATE="$HOME/.local/state/xvi-teleop"
REQ="$STATE/holo_record.request"
ST="$STATE/holo_record.status.json"
get() { python3 -c "import json,sys; print(json.load(open(sys.argv[1])).get(sys.argv[2],''))" "$ST" "$1" 2>/dev/null || true; }
alive() { local p; p=$(get pid); [ -n "$p" ] && kill -0 "$p" 2>/dev/null; }
summary() { echo "[holo-rec] state=$(get state) $(get seconds)s frames=$(get frames) dropped=$(get dropped) size=$(( $(get bytes || echo 0) / 1000000 ))MB $(get file)"; }
case "${1:-status}" in
  start)
    alive || { echo "[holo-rec] holo is not running with video. Start it first: ./h2wbc holo up safe" >&2; exit 1; }
    case "$(get state)" in recording|waiting_for_video) echo "[holo-rec] already recording: $(get file)"; exit 0 ;; esac
    rm -f "$REQ"; sleep 0.5   # withdraw a finished/failed request so this one is new
    touch "$REQ"
    for _ in $(seq 1 40); do
      case "$(get state)" in
        recording) echo "[holo-rec] RECORDING -> $(get file)"; exit 0 ;;
        failed) echo "[holo-rec] FAILED: $(get error)" >&2; rm -f "$REQ"; exit 1 ;;
      esac
      sleep 0.2
    done
    rm -f "$REQ"
    echo "[holo-rec] no video arrived in 8 s; request withdrawn. Check the cameras (./h2wbc holo up output)." >&2
    exit 1 ;;
  stop)
    rm -f "$REQ"
    alive || { echo "[holo-rec] holo is not running"; summary; exit 0; }
    for _ in $(seq 1 60); do
      case "$(get state)" in recording|waiting_for_video) sleep 0.2 ;; *) break ;; esac
    done
    summary
    [ "$(get state)" = done ] || { echo "[holo-rec] $(get error)" >&2; exit 1; } ;;
  status) alive || echo "[holo-rec] holo is not running"; summary ;;
  *) echo "Usage: scripts/holo_rec.sh start|stop|status" >&2; exit 2 ;;
esac
