#!/usr/bin/env bash
# Lint and format check for this repository's Python sources (configured in pyproject.toml).
#   ./h2wbc lint          check only (exits non-zero on any finding)
#   ./h2wbc lint --fix    apply ruff fixes and black formatting
# Install pinned tools with: pip install -r scripts/requirements/dev.txt  (or use uvx automatically)
set -euo pipefail
cd "$(dirname "$0")/.."

fix=false
case "${1:-}" in
  --fix) fix=true ;;
  "") ;;
  *) echo "usage: $0 [--fix]" >&2; exit 2 ;;
esac

run_tool() {
  local tool="$1"
  local ver="$2"
  shift 2
  if python3 -m "$tool" --version >/dev/null 2>&1; then
    python3 -m "$tool" "$@"
  elif command -v uvx >/dev/null 2>&1; then
    uvx --quiet "${tool}==${ver}" "$@"
  else
    echo "$tool not found: pip install -r scripts/requirements/dev.txt" >&2
    exit 1
  fi
}

if $fix; then
  run_tool ruff 0.17.6 check --fix .
  run_tool black 26.10.1 .
else
  run_tool ruff 0.17.6 check .
  run_tool black 26.10.1 --check .
fi
echo "lint passed"
