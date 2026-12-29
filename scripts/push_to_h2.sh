#!/usr/bin/env bash
# Sync this H2 WBC deployment package to a remote Jetson AGX Thor host (motor-free).
# Usage: scripts/push_to_h2.sh <ssh-target> [remote-dir]
set -euo pipefail
TARGET="${1:?usage: $0 <ssh-target> [remote-dir]}"
REMOTE_DIR="${2:-~/xvi-h2-wbc}"
ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
rsync -avz --delete \
  --exclude='/.git/' --exclude='/cpp/thirdparty/unitree_sdk2/.git' --exclude='/build/' --exclude='/runs/' --exclude='/logs/' \
  --exclude='/third_party/' --exclude='/.deps/' --exclude='/host.env' \
  --exclude='/FINAL_PREFLIGHT.json' --exclude='/cpp/target/' \
  --exclude='/runtime/sidecar/receipts/' --exclude='/runtime/sidecar/session.lock' \
  --exclude='/runtime/sidecar/xrt_service.log' --exclude='__pycache__/' \
  --exclude='.pytest_cache/' --exclude='.ruff_cache/' --exclude='*.pyc' --exclude='*.trt' \
  "$ROOT/" "${TARGET}:${REMOTE_DIR}/"
echo "[push] Synced $ROOT -> ${TARGET}:${REMOTE_DIR}"
echo "[push] Next on target: cd ${REMOTE_DIR} && ./h2wbc prepare --keep-engines"
