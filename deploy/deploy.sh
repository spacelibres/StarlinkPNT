#!/usr/bin/env bash
set -euo pipefail

# LeoSOP deploy script. Runs as the `leosop` user.
PATH="/home/leosop/.cargo/bin:/usr/local/bin:/usr/bin:/bin"
export PATH
export TMPDIR="/srv/leosop/tmp"
export CARGO_BUILD_JOBS="${CARGO_BUILD_JOBS:-1}"

REPO="/srv/leosop/repo"
CURRENT="/srv/leosop/current"
LOG="/srv/leosop/deploy.log"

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
