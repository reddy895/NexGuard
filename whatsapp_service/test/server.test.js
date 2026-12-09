'use strict';

const test = require('node:test');
const assert = require('node:assert/strict');
const fs = require('node:fs');
const os = require('node:os');
const path = require('node:path');
const { createServer } = require('../src/server');
const { DispatchLedger } = require('../src/dedup');

const JPEG = Buffer.concat([Buffer.from([0xff, 0xd8, 0xff, 0xe0]), Buffer.alloc(32)]);

function payload(id = 'NG-00001') {
  return {
    incident_id: id,
    camera_id: 'CAM-01',
    location: 'Main junction',
    classification: 'accident',
    confidence: 0.9,
    timestamp: '2026-01-01T10:00:00+00:00',
    notes: 'test',
  };
}

class FakeClient {
  constructor(result, status = { ready: true, state: 'ready', dry_run: false }) {
    this.result = result;
    this.status = status;
    this.calls = [];
  }

  getStatus() {
    return this.status;
  }

  async sendIncident(body, snapshotPath) {
    this.calls.push({ body, snapshotPath, existed: snapshotPath ? fs.existsSync(snapshotPath) : false });
    return this.result;
  }
}

async function start(t, options = {}) {
  const directory = fs.mkdtempSync(path.join(os.tmpdir(), 'nexguard-wa-'));
  const config = {
    apiKey: 'key',
    dryRun: false,
    maxImageBytes: options.maxImageBytes || 1024,
    ackTimeoutMs: 5,
    sessionDir: directory,
    target: '919876543210',
  };
  const client = options.client || new FakeClient({ ok: true, status: 'delivered', message_id: 'm1', ack: 2, delivered: true, dry_run: false });
  const ledger = new DispatchLedger(path.join(directory, 'ledger.json'));
  const app = createServer({ config, client, ledger, logger: { error() {} } });
  const server = await new Promise((resolve) => {
    const instance = app.listen(0, '127.0.0.1', () => resolve(instance));
  });
  t.after(() => {
    server.close();
    fs.rmSync(directory, { recursive: true, force: true });
  });
  return { base: `http://127.0.0.1:${server.address().port}`, client, ledger, config };
}

function form(body, snapshot) {
  const data = new FormData();
  data.append('payload', JSON.stringify(body));
  if (snapshot) data.append('snapshot', new Blob([snapshot], { type: 'image/jpeg' }), 'snap.jpg');
  return data;
}

test('health is public and reports readiness', async (t) => {
  const { base } = await start(t);
  const response = await fetch(`${base}/health`);
  assert.equal(response.status, 200);
  const body = await response.json();
  assert.equal(body.ok, true);
  assert.equal(body.ready, true);
});

test('dispatch requires the shared API key', async (t) => {
  const { base } = await start(t);
  const response = await fetch(`${base}/dispatch`, { method: 'POST', body: form(payload()) });
  assert.equal(response.status, 401);
});

test('dispatch sends snapshot and records delivery', async (t) => {
  const { base, client, ledger } = await start(t);
  const first = await fetch(`${base}/dispatch`, {
    method: 'POST',
    headers: { 'X-API-Key': 'key' },
    body: form(payload(), JPEG),
  });
  assert.equal(first.status, 200);
  const body = await first.json();
  assert.equal(body.status, 'delivered');
  assert.equal(client.calls.length, 1);
  assert.equal(client.calls[0].existed, true);
  assert.equal(ledger.get('NG-00001').delivered, true);

  const second = await fetch(`${base}/dispatch`, {
    method: 'POST',
    headers: { 'X-API-Key': 'key' },
    body: form(payload()),
  });
  assert.equal(second.status, 200);
  assert.equal((await second.json()).duplicate, true);
  assert.equal(client.calls.length, 1);
});

test('invalid payloads are rejected', async (t) => {
  const { base } = await start(t);
  const bad = await fetch(`${base}/dispatch`, {
    method: 'POST',
    headers: { 'X-API-Key': 'key' },
    body: form({ ...payload(), confidence: 2 }),
  });
  assert.equal(bad.status, 400);
});

test('oversized snapshots are rejected', async (t) => {
  const { base } = await start(t, { maxImageBytes: 8 });
  const response = await fetch(`${base}/dispatch`, {
    method: 'POST',
    headers: { 'X-API-Key': 'key' },
    body: form(payload(), JPEG),
  });
  assert.equal(response.status, 413);
});

test('not-ready client returns 503', async (t) => {
  const fake = new FakeClient(null, { ready: false, state: 'starting', dry_run: false });
  fake.sendIncident = async () => {
    const error = new Error('not ready');
    error.statusCode = 503;
    throw error;
  };
  const { base } = await start(t, { client: fake });
  const response = await fetch(`${base}/dispatch`, {
    method: 'POST',
    headers: { 'X-API-Key': 'key' },
    body: form(payload()),
  });
  assert.equal(response.status, 503);
});
