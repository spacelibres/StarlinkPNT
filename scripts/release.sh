#!/usr/bin/env bash
set -euo pipefail

usage() {
  echo "usage: $0 X.Y.Z" >&2
  exit 2
}

version="${1:-}"
[[ -n "$version" ]] || usage

cd "$(dirname "$0")/.."

if ! git diff --quiet || ! git diff --cached --quiet; then
  echo "error: working tree is dirty; commit your changes first" >&2
  exit 1
fi

cargo_version="$(sed -n 's/^version = "\(.*\)"/\1/p' Cargo.toml | head -n1)"
if [[ "$cargo_version" != "$version" ]]; then
  echo "error: Cargo.toml version is '$cargo_version', expected '$version'" >&2
  exit 1
fi

if ! grep -q "^## \[$version\]" CHANGELOG.md; then
  echo "error: CHANGELOG.md has no '## [$version]' entry" >&2
  exit 1
fi

for file in web/product.js web/app.js web/selftest.html; do
  if ! grep -q "starlinkpnt_wasm.js?v=$version" "$file"; then
    echo "error: $file is missing starlinkpnt_wasm.js?v=$version" >&2
    exit 1
  fi
done

for file in web/index.html web/advanced.html web/selftest.html; do
  if ! grep -q "style.css?v=$version" "$file"; then
    echo "error: $file is missing style.css?v=$version" >&2
    exit 1
  fi
done

if ! grep -q "product.js?v=$version" web/index.html; then
  echo "error: web/index.html is missing product.js?v=$version" >&2
  exit 1
fi

if ! grep -q "app.js?v=$version" web/advanced.html; then
  echo "error: web/advanced.html is missing app.js?v=$version" >&2
  exit 1
fi

tag="v$version"
if git rev-parse --verify "$tag" >/dev/null 2>&1; then
  echo "error: tag $tag already exists" >&2
  exit 1
fi

latest="$(git describe --tags --abbrev=0 2>/dev/null || true)"
if [[ -n "$latest" ]] && [[ "$(git rev-parse "$latest")" == "$(git rev-parse HEAD)" ]]; then
  echo "error: HEAD is already tagged as $latest; create a new commit first" >&2
  exit 1
fi

git tag -a "$tag" -m "StarlinkPNT $version"
GIT_TERMINAL_PROMPT=0 git push origin main --tags
echo "released $tag"
