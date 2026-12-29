#!/usr/bin/env bash
# Builds the optional GPU module of the holographic picture (about 10 s). Without it holo runs on the CPU.
# holo_up.sh calls this by itself when the library is missing or older than its source.
set -euo pipefail
ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
SRC="$ROOT/runtime/xvi_teleop/video/holo_gpu.cu"; OUT="$ROOT/build/libholo_gpu.so"
[ "${1:-}" = --if-needed ] && [ "$OUT" -nt "$SRC" ] && exit 0
NVCC="${NVCC:-/usr/local/cuda/bin/nvcc}"
[ -x "$NVCC" ] || { echo "[holo-gpu] no nvcc, holo will use the CPU" >&2; exit 1; }
mkdir -p "$ROOT/build"
"$NVCC" -O3 -std=c++17 -arch=native -shared -Xcompiler -fPIC -o "$OUT.tmp.$$" "$SRC" && mv "$OUT.tmp.$$" "$OUT"
echo "[holo-gpu] built $OUT"
