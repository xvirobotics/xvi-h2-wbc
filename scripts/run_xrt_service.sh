#!/usr/bin/env bash
set -euo pipefail
ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
/usr/bin/python3 "$ROOT/runtime/cli/launch.py" --verify-only
DIR="$(/usr/bin/python3 "$ROOT/runtime/cli/host.py" XVI_XRT_SERVICE_DIR)"
if /usr/bin/pgrep -f '(^|/)RoboticsServiceProcess( |$)' >/dev/null 2>&1; then
  echo 'RoboticsServiceProcess already running; keep its current terminal.'
  exit 0
fi
ARCH="$(uname -m)"
if [ "$ARCH" = "aarch64" ]; then
  SDK_SUB="$DIR/SDK/arm64"
elif [ -d "$DIR/SDK/x64" ]; then
  SDK_SUB="$DIR/SDK/x64"
else
  SDK_SUB="$DIR/SDK/x86_64"
fi
export LD_LIBRARY_PATH="$DIR:$DIR/lib:$SDK_SUB${LD_LIBRARY_PATH:+:$LD_LIBRARY_PATH}"
export QT_PLUGIN_PATH="$DIR/plugins/"
export QT_QML_PATH="$DIR/qml/"
cd "$DIR"
exec ./RoboticsServiceProcess
