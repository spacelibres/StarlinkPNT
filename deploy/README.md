# LeoSOP deployment

This directory contains the server-side deployment files for
**https://leosop.com** on the VPS.

## Server layout

| Path | Purpose |
|---|---|
| `/srv/leosop/repo` | Git checkout of `spacelibres/LeoSOP` |
| `/srv/leosop/current` | Published static site served by Caddy |
| `/srv/leosop/deploy.sh` | Build + publish script (runs as `leosop`) |
| `/srv/leosop/webhook.js` | GitHub webhook receiver (127.0.0.1:8790) |
| `/srv/leosop/deploy.log` | Deploy output |
| `/srv/leosop/webhook.log` | Webhook output |
| `/srv/leosop/status.json` | Last deploy state |
| `/etc/leosop/webhook.secret` | GitHub webhook secret (mode 600) |
| `/etc/caddy/conf.d/leosop.caddy` | Caddy site config |

## What a deploy does

1. GitHub sends a `push` to `/_deploy`.
2. `webhook.js` verifies `X-Hub-Signature-256` with the shared secret.
3. `deploy.sh` fetches `origin/main`, resets the checkout, runs
   `./build-wasm.sh`, and rsyncs `web/` into `/srv/leosop/current`.
4. Caddy serves `/srv/leosop/current` for `leosop.com` and
   `www.leosop.com`.

## Initial setup

```bash
# on the VPS, as root
apt-get install -y binaryen
# wasm-pack is installed at /usr/local/bin/wasm-pack

useradd -m -s /bin/bash leosop
mkdir -p /srv/leosop/{repo,current,tmp} /etc/leosop
chown -R leosop:leosop /srv/leosop /etc/leosop

# install the deploy files
cp deploy/deploy.sh /srv/leosop/deploy.sh
cp deploy/webhook.js /srv/leosop/webhook.js
chown leosop:leosop /srv/leosop/deploy.sh /srv/leosop/webhook.js
chmod 755 /srv/leosop/deploy.sh

openssl rand -hex 32 > /etc/leosop/webhook.secret
chown leosop:leosop /etc/leosop/webhook.secret
chmod 600 /etc/leosop/webhook.secret

cp deploy/leosop-webhook.service /etc/systemd/system/
systemctl daemon-reload
systemctl enable --now leosop-webhook

cp deploy/leosop.caddy /etc/caddy/conf.d/
caddy validate --config /etc/caddy/Caddyfile
systemctl reload caddy
```

## Switching an existing host to the new domain

If the VPS already serves the published site under an older site block, add the
LeoSOP virtual host and reuse the existing publish directory:

```bash
sudo ./deploy/apply-site.sh
# or, if several roots exist:
sudo SITE_ROOT=/srv/leosop/current ./deploy/apply-site.sh
```

The script writes `/etc/caddy/conf.d/leosop.caddy`, validates the Caddyfile and
reloads Caddy. It does not remove the old site block; delete that block after
`https://leosop.com/` is confirmed. A push to `main` then rebuilds the WASM
package and publishes `web/` through the existing webhook.

## DNS

Point both records to this VPS:

```text
leosop.com      A  176.122.160.172
www.leosop.com  A  176.122.160.172
```

Caddy obtains Let's Encrypt certificates automatically after DNS resolves to
this host.

## GitHub webhook

Repository → Settings → Webhooks → Add webhook:

- **Payload URL**: `https://leosop.com/_deploy`
- **Content type**: `application/json`
- **Secret**: contents of `/etc/leosop/webhook.secret`
- **SSL verification**: enabled
- **Events**: Just the `push` event

GitHub sends a `ping` immediately; the webhook should answer `200`.

## Manual checks

```bash
# webhook health (local only)
curl -s http://127.0.0.1:8790/health

# signature check
node /srv/leosop/repo/deploy/test-webhook.js

# run a deploy manually
su - leosop -c /srv/leosop/deploy.sh
tail -n 40 /srv/leosop/deploy.log

# site
curl -I https://leosop.com/
```
