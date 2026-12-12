#!/usr/bin/env sh
# Build the browser package and print how to serve it.
set -eu

# Always start from a clean package so stale hashed/renamed builds cannot be
# served alongside the current one.
rm -rf web/pkg

wasm-pack build --target web \
  --out-dir web/pkg --out-name leosop_wasm \
  --no-default-features --features wasm

# Cache-bust the generated WASM URL so browsers cannot keep an old build.
VERSION="$(sed -n 's/^version = "\(.*\)"/\1/p' Cargo.toml | head -n1)"
if [ -z "$VERSION" ]; then
  echo "error: could not read version from Cargo.toml" >&2
  exit 1
fi
sed -i "s/leosop_wasm_bg\.wasm/leosop_wasm_bg.wasm?v=$VERSION/g" web/pkg/leosop_wasm.js

echo
echo "Built web/pkg"
echo "Serve with:  npx --yes http-server web -p 8080 -a 127.0.0.1"
echo "Then open:   http://127.0.0.1:8080"
