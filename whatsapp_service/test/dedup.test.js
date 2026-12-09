'use strict';

const test = require('node:test');
const assert = require('node:assert/strict');
const fs = require('node:fs');
const os = require('node:os');
const path = require('node:path');
const { DispatchLedger } = require('../src/dedup');

test('persists deliveries and acknowledgements', () => {
  const directory = fs.mkdtempSync(path.join(os.tmpdir(), 'nexguard-ledger-'));
  const file = path.join(directory, 'ledger.json');
  const ledger = new DispatchLedger(file);
  assert.equal(ledger.get('NG-00001'), null);
  ledger.record('NG-00001', { messageId: 'm1', ack: 1, delivered: false });
  ledger.updateAck('NG-00001', 2);

  const reloaded = new DispatchLedger(file);
  const entry = reloaded.get('NG-00001');
  assert.equal(entry.messageId, 'm1');
  assert.equal(entry.ack, 2);
  assert.equal(entry.delivered, true);
  fs.rmSync(directory, { recursive: true, force: true });
});
