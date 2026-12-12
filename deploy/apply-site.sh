#!/usr/bin/env bash
# Install the LeoSOP Caddy site for leosop.com and reload Caddy.
#
# Usage (as root):
#   SITE_ROOT=/path/to/published/site ./deploy/apply-site.sh
#
# If SITE_ROOT is omitted the script tries to reuse the root already configured
# in /etc/caddy. It never deletes an existing site; it only adds the LeoSOP
# site block.
set -euo pipefail

DOMAIN="leosop.com"
WWW_DOMAIN="www.leosop.com"
CONF="${CADDY_CONF:-/etc/caddy/conf.d/leosop.caddy}"

if [[ "${EUID}" -ne 0 ]]; then
  echo "error: run as root" >&2
  exit 1
fi

ROOT="${SITE_ROOT:-${1:-}}"
if [[ -z "$ROOT" ]]; then
  ROOT="$(grep -RhsE '^[[:space:]]*root[[:space:]]+\*' /etc/caddy 2>/dev/null | awk '{print $3}' | head -n1 || true)"
fi
if [[ -z "$ROOT" ]]; then
  echo "error: no site root found; set SITE_ROOT=/path/to/published/site" >&2
  exit 1
fi
if [[ ! -d "$ROOT" ]]; then
  echo "error: $ROOT is not a directory" >&2
  exit 1
fi

echo "serving $ROOT for $DOMAIN and $WWW_DOMAIN"
install -d "$(dirname "$CONF")"

cat > "$CONF" <<EOF
$DOMAIN, $WWW_DOMAIN {
	encode zstd gzip

	@deploy path /_deploy
	handle @deploy {
		reverse_proxy 127.0.0.1:8790
	}

	@no_cache path /index.html /advanced.html /selftest.html /product.js /app.js /style.css
	header @no_cache Cache-Control "no-cache"

	@pkg path /pkg/*
	header @pkg Cache-Control "no-cache"

	@assets path /assets/*
	header @assets Cache-Control "public, max-age=86400"

	handle {
		root * $ROOT
		try_files {path} {path}/ =404
		file_server
	}
}
EOF

caddy fmt --overwrite "$CONF"
caddy validate --config /etc/caddy/Caddyfile
systemctl reload caddy

echo "done: https://$WWW_DOMAIN/"
