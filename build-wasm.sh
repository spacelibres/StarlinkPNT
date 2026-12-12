#!/usr/bin/env sh
# Build the browser package and print how to serve it.
set -eu

# The public site is offline pending the rebrand: never publish a WASM package
# from web/, and clear any package left by an earlier deploy.
rm -rf web/pkg

wasm-pack build --target web \
  --out-dir web-offline/pkg --out-name starlinkpnt_wasm \
  --no-default-features --features wasm

# Cache-bust the generated WASM URL so browsers cannot keep an old build.
VERSION="$(sed -n 's/^version = "\(.*\)"/\1/p' Cargo.toml | head -n1)"
if [ -z "$VERSION" ]; then
  echo "error: could not read version from Cargo.toml" >&2
  exit 1
fi
sed -i "s/starlinkpnt_wasm_bg\.wasm/starlinkpnt_wasm_bg.wasm?v=$VERSION/g" web-offline/pkg/starlinkpnt_wasm.js

echo
echo "Built web-offline/pkg (site is offline; restore web/pkg with the rebrand)"
