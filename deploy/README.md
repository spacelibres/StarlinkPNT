# StarlinkPNT deployment

This directory contains the server-side deployment files for
**https://starlinkpnt.com** on the VPS.

## Server layout

| Path | Purpose |
|---|---|
| `/srv/starlinkpnt/repo` | Git checkout of `spacelibres/StarlinkPNT` |
| `/srv/starlinkpnt/current` | Published static site served by Caddy |
| `/srv/starlinkpnt/deploy.sh` | Build + publish script (runs as `starlinkpnt`) |
| `/srv/starlinkpnt/webhook.js` | GitHub webhook receiver (127.0.0.1:8790) |
| `/srv/starlinkpnt/deploy.log` | Deploy output |
| `/srv/starlinkpnt/webhook.log` | Webhook output |
| `/srv/starlinkpnt/status.json` | Last deploy state |
| `/etc/starlinkpnt/webhook.secret` | GitHub webhook secret (mode 600) |
| `/etc/caddy/conf.d/starlinkpnt.caddy` | Caddy site config |

## What a deploy does

1. GitHub sends a `push` to `/_deploy`.
2. `webhook.js` verifies `X-Hub-Signature-256` with the shared secret.
3. `deploy.sh` fetches `origin/main`, resets the checkout, runs
   `./build-wasm.sh`, and rsyncs `web/` into `/srv/starlinkpnt/current`.
4. Caddy serves `/srv/starlinkpnt/current` for `starlinkpnt.com` and
   `www.starlinkpnt.com`.

## Initial setup

```bash
# on the VPS, as root
apt-get install -y binaryen
# wasm-pack is installed at /usr/local/bin/wasm-pack

useradd -m -s /bin/bash starlinkpnt
mkdir -p /srv/starlinkpnt/{repo,current,tmp} /etc/starlinkpnt
chown -R starlinkpnt:starlinkpnt /srv/starlinkpnt /etc/starlinkpnt

# install the deploy files
cp deploy/deploy.sh /srv/starlinkpnt/deploy.sh
cp deploy/webhook.js /srv/starlinkpnt/webhook.js
chown starlinkpnt:starlinkpnt /srv/starlinkpnt/deploy.sh /srv/starlinkpnt/webhook.js
chmod 755 /srv/starlinkpnt/deploy.sh

openssl rand -hex 32 > /etc/starlinkpnt/webhook.secret
chown starlinkpnt:starlinkpnt /etc/starlinkpnt/webhook.secret
chmod 600 /etc/starlinkpnt/webhook.secret

cp deploy/starlinkpnt-webhook.service /etc/systemd/system/
systemctl daemon-reload
systemctl enable --now starlinkpnt-webhook

cp deploy/starlinkpnt.caddy /etc/caddy/conf.d/
caddy validate --config /etc/caddy/Caddyfile
systemctl reload caddy
```

## DNS

Point both records to this VPS:

```text
starlinkpnt.com      A  176.122.160.172
www.starlinkpnt.com  A  176.122.160.172
```

Caddy obtains Let's Encrypt certificates automatically after DNS resolves to
this host.

## GitHub webhook

Repository → Settings → Webhooks → Add webhook:

- **Payload URL**: `https://starlinkpnt.com/_deploy`
- **Content type**: `application/json`
- **Secret**: contents of `/etc/starlinkpnt/webhook.secret`
- **SSL verification**: enabled
- **Events**: Just the `push` event

GitHub sends a `ping` immediately; the webhook should answer `200`.

## Manual checks

```bash
# webhook health (local only)
curl -s http://127.0.0.1:8790/health

# signature check
node /srv/starlinkpnt/repo/deploy/test-webhook.js

# run a deploy manually
su - starlinkpnt -c /srv/starlinkpnt/deploy.sh
tail -n 40 /srv/starlinkpnt/deploy.log

# site
curl -I https://starlinkpnt.com/
```
