'use strict';

const test = require('node:test');
const assert = require('node:assert/strict');
const fs = require('node:fs');
const os = require('node:os');
const path = require('node:path');
const { WhatsAppClient } = require('../src/client');
const { DispatchLedger } = require('../src/dedup');
const { createServer } = require('../src/server');

test('dry-run service accepts a dispatch without a WhatsApp session', async (t) => {
  const directory = fs.mkdtempSync(path.join(os.tmpdir(), 'nexguard-wa-service-'));
  const config = {
    apiKey: 'key',
    dryRun: true,
    maxImageBytes: 1024,
    ackTimeoutMs: 5,
    sessionDir: directory,
    target: '',
    chromePath: '',
  };
  const client = new WhatsAppClient(config, { info() {}, warn() {}, error() {} });
  await client.start();
  const ledger = new DispatchLedger(path.join(directory, 'ledger.json'));
  const app = createServer({ config, client, ledger, logger: { error() {} } });
  const server = await new Promise((resolve) => {
    const instance = app.listen(0, '127.0.0.1', () => resolve(instance));
  });
  t.after(async () => {
    server.close();
    await client.stop();
    fs.rmSync(directory, { recursive: true, force: true });
  });
  const base = `http://127.0.0.1:${server.address().port}`;

  const health = await (await fetch(`${base}/health`)).json();
  assert.equal(health.ready, true);
  assert.equal(health.dry_run, true);

  const body = new FormData();
  body.append('payload', JSON.stringify({
    incident_id: 'NG-00007',
    camera_id: 'CAM-01',
    classification: 'accident',
    confidence: 0.9,
    timestamp: '2026-01-01T10:00:00+00:00',
  }));
  const response = await fetch(`${base}/dispatch`, {
    method: 'POST',
    headers: { 'X-API-Key': 'key' },
    body,
  });
  assert.equal(response.status, 200);
  const result = await response.json();
  assert.equal(result.status, 'dry_run');
  assert.equal(result.duplicate, false);
  assert.equal(ledger.get('NG-00007'), null);
});
