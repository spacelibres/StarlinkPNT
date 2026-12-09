'use strict';

// Sends a GitHub-style `ping` to the local webhook and prints the response.
// Run on the VPS as the `starlinkpnt` user: node deploy/test-webhook.js

const fs = require('fs');
const crypto = require('crypto');
const http = require('http');

const secret = fs.readFileSync('/etc/starlinkpnt/webhook.secret', 'utf8').trim();
const body = Buffer.from(JSON.stringify({ zen: 'Keep it simple.' }));
const signature =
  'sha256=' + crypto.createHmac('sha256', secret).update(body).digest('hex');

const req = http.request(
  {
    host: '127.0.0.1',
    port: 8790,
    path: '/_deploy',
    method: 'POST',
    headers: {
      'content-type': 'application/json',
      'x-github-event': 'ping',
      'x-hub-signature-256': signature,
      'content-length': body.length,
    },
  },
  (res) => {
    console.log('status', res.statusCode);
    res.pipe(process.stdout);
  },
);
req.end(body);
