#!/usr/bin/env sh
# Build the browser package and print how to serve it.
set -eu

wasm-pack build --target web \
  --out-dir web/pkg --out-name starlinkpnt_wasm \
  --no-default-features --features wasm

echo
echo "Built web/pkg"
echo "Serve with:  npx --yes http-server web -p 8080 -a 127.0.0.1"
echo "Then open:   http://127.0.0.1:8080"
