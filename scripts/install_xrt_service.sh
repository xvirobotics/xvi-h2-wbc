#!/usr/bin/env bash
# Install the XRoboToolkit PC service (PICO tracking input) into ~/apps/roboticsservice. No sudo, no motors.
#   scripts/install_xrt_service.sh                 # download the two pinned packages
#   PKG_DIR=<dir> scripts/install_xrt_service.sh   # use packages already in <dir> (offline)
# The service is built against ICU 70, which Ubuntu 24.04 no longer ships, so its libraries are added next to it.
set -euo pipefail
DEST="${XVI_XRT_SERVICE_DIR:-$HOME/apps/roboticsservice}"
[ "$(uname -m)" = aarch64 ] || [ "${ALLOW_ANY_ARCH:-0}" = 1 ] || { echo "aarch64 only" >&2; exit 1; }
if [ -e "$DEST" ]; then echo "already present: $DEST (move it away to reinstall)"; exit 0; fi
SVC=XRoboToolkit-PC-Service-headless_1.0.0.0_arm64.deb
SVC_URL=https://github.com/XR-Robotics/XRoboToolkit-PC-Service/releases/download/v1.0.0/$SVC
SVC_SHA=532c605dfa1a02b05b7c285b856c91771c78623cded30ef5b16ea371de49ed5f
ICU=libicu70_70.1-2_arm64.deb
ICU_URL=http://ports.ubuntu.com/pool/main/i/icu/$ICU
ICU_SHA=ac68372cf4a976e6a206858fd9b28c68e49d37d650b9b8653270038a6e7bc174
tmp="$(mktemp -d)"; trap 'rm -rf "$tmp"' EXIT
fetch() { # name url sha256
  if [ -n "${PKG_DIR:-}" ]; then cp "$PKG_DIR/$1" "$tmp/$1"; else curl -fL --retry 3 -o "$tmp/$1" "$2"; fi
  echo "$3  $tmp/$1" | sha256sum -c --quiet - || { echo "checksum mismatch: $1" >&2; exit 1; }
}
fetch "$SVC" "$SVC_URL" "$SVC_SHA"
fetch "$ICU" "$ICU_URL" "$ICU_SHA"
dpkg-deb -x "$tmp/$SVC" "$tmp/svc"
dpkg-deb -x "$tmp/$ICU" "$tmp/icu"
cp -a "$tmp"/icu/usr/lib/aarch64-linux-gnu/libicu*.so.70* "$tmp/svc/opt/apps/roboticsservice/lib/"
mkdir -p "$(dirname "$DEST")"
mv "$tmp/svc/opt/apps/roboticsservice" "$DEST"
echo "installed: $DEST"
