'use strict';

const http = require('http');
const crypto = require('crypto');
const fs = require('fs');
const { spawn } = require('child_process');

const PORT = 8790;
const SECRET_FILE = '/etc/starlinkpnt/webhook.secret';
const DEPLOY_SCRIPT = '/srv/starlinkpnt/deploy.sh';
const STATUS_FILE = '/srv/starlinkpnt/status.json';
const LOG_FILE = '/srv/starlinkpnt/webhook.log';

const secret = fs.readFileSync(SECRET_FILE, 'utf8').trim();
let deploying = false;
let pending = false;

function log(line) {
  fs.appendFileSync(LOG_FILE, `${new Date().toISOString()} ${line}\n`);
}

function status(state, extra = {}) {
  const body = { state, at: new Date().toISOString(), ...extra };
  fs.writeFileSync(STATUS_FILE, JSON.stringify(body, null, 2));
}

function verify(body, signature) {
  if (!signature || !signature.startsWith('sha256=')) return false;
  const expected = crypto.createHmac('sha256', secret).update(body).digest('hex');
  const given = signature.slice('sha256='.length);
  const a = Buffer.from(expected, 'utf8');
  const b = Buffer.from(given, 'utf8');
  return a.length === b.length && crypto.timingSafeEqual(a, b);
}

function runDeploy(reason) {
  if (deploying) {
    pending = true;
    log(`deploy already running; queued (${reason})`);
    return;
  }
  deploying = true;
  status('deploying', { reason });
  log(`deploy start (${reason})`);

  const child = spawn(DEPLOY_SCRIPT, [], { stdio: ['ignore', 'pipe', 'pipe'] });
  child.stdout.on('data', (d) => fs.appendFileSync(LOG_FILE, d));
  child.stderr.on('data', (d) => fs.appendFileSync(LOG_FILE, d));
  child.on('exit', (code) => {
    deploying = false;
    status(code === 0 ? 'success' : 'failed', { reason, code });
    log(`deploy exit ${code} (${reason})`);
    if (pending) {
      pending = false;
      runDeploy('queued push');
    }
  });
}

const server = http.createServer((req, res) => {
  if (req.method === 'GET' && req.url === '/health') {
    res.writeHead(200, { 'Content-Type': 'application/json' });
    res.end(JSON.stringify({ ok: true, deploying }));
    return;
  }

  if (req.method !== 'POST' || req.url !== '/_deploy') {
    res.writeHead(404);
    res.end('not found');
    return;
  }

  const chunks = [];
  let size = 0;
  req.on('data', (chunk) => {
    size += chunk.length;
    if (size > 5 * 1024 * 1024) {
      res.writeHead(413);
      res.end('payload too large');
      req.destroy();
      return;
    }
    chunks.push(chunk);
  });

  req.on('end', () => {
    const body = Buffer.concat(chunks);
    if (!verify(body, req.headers['x-hub-signature-256'])) {
      log('rejected: bad signature');
      res.writeHead(401);
      res.end('invalid signature');
      return;
    }

    const event = req.headers['x-github-event'];
    if (event === 'ping') {
      res.writeHead(200, { 'Content-Type': 'application/json' });
      res.end(JSON.stringify({ ok: true, pong: true }));
      return;
    }
    if (event !== 'push') {
      res.writeHead(204);
      res.end();
      return;
    }

    let payload;
    try {
      payload = JSON.parse(body.toString('utf8'));
    } catch {
      res.writeHead(400);
      res.end('invalid json');
      return;
    }

    if (payload.ref !== 'refs/heads/main') {
      res.writeHead(204);
      res.end();
      return;
    }

    res.writeHead(202, { 'Content-Type': 'application/json' });
    res.end(JSON.stringify({ ok: true, queued: true }));

    const head = payload.after ? payload.after.slice(0, 7) : 'unknown';
    runDeploy(`push ${head}`);
  });
});

server.listen(PORT, '127.0.0.1', () => {
  log(`webhook listening on 127.0.0.1:${PORT}`);
});
