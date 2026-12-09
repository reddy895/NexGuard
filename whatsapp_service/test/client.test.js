'use strict';

const test = require('node:test');
const assert = require('node:assert/strict');
const { WhatsAppClient, WhatsAppError } = require('../src/client');

const config = {
  dryRun: true,
  target: '919876543210',
  chromePath: '',
  sessionDir: '/tmp/nexguard-session',
  ackTimeoutMs: 10,
};

test('dry-run client sends nothing and reports ready', async () => {
  const client = new WhatsAppClient(config, { info() {}, warn() {}, error() {} });
  await client.start();
  assert.equal(client.getStatus().ready, true);
  const result = await client.sendIncident({}, null);
  assert.equal(result.status, 'dry_run');
  assert.equal(result.delivered, false);
});

test('live client rejects sends before ready', async () => {
  const client = new WhatsAppClient({ ...config, dryRun: false }, { info() {}, warn() {}, error() {} });
  await assert.rejects(
    () => client.sendIncident({}, null),
    (error) => error instanceof WhatsAppError && error.code === 'NOT_READY' && error.statusCode === 503,
  );
});
