#!/usr/bin/env bash
set -euo pipefail

# StarlinkPNT deploy script. Runs as the `starlinkpnt` user.
PATH="/home/starlinkpnt/.cargo/bin:/usr/local/bin:/usr/bin:/bin"
export PATH
export TMPDIR="/srv/starlinkpnt/tmp"
export CARGO_BUILD_JOBS="${CARGO_BUILD_JOBS:-1}"

REPO="/srv/starlinkpnt/repo"
CURRENT="/srv/starlinkpnt/current"
LOG="/srv/starlinkpnt/deploy.log"

mkdir -p "$TMPDIR"

{
  echo "=== deploy start $(date -Is) ==="
  cd "$REPO"

  if git ls-remote --exit-code --heads origin main >/dev/null 2>&1; then
    git fetch --prune origin
    git reset --hard origin/main
    echo "checked out $(git rev-parse --short HEAD)"
  else
    echo "origin/main not available yet; deploying the current working tree"
  fi

  ./build-wasm.sh
  mkdir -p "$CURRENT"
  rsync -a --delete "$REPO/web/" "$CURRENT/"
  echo "=== deploy ok $(date -Is) ==="
} >> "$LOG" 2>&1
