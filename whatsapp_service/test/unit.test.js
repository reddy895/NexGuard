'use strict';

const test = require('node:test');
const assert = require('node:assert/strict');
const { EventEmitter } = require('node:events');
const fs = require('node:fs');
const os = require('node:os');
const path = require('node:path');

const { loadConfig, validateConfig, validateRecipient } = require('../config');
const { formatIncidentMessage } = require('../formatter');
const { WhatsAppSessionManager } = require('../qr_auth');

test('validateRecipient accepts digits and rejects placeholder', () => {
  assert.equal(validateRecipient('91XXXXXXXXXX').valid, false);
  assert.equal(validateRecipient('abc').valid, false);
  const ok = validateRecipient('919876543210');
  assert.equal(ok.valid, true);
  assert.equal(ok.chatId, '919876543210@c.us');
});

test('validateConfig enforces valid recipient when productionDispatch=true', () => {
  const cfg = loadConfig({
    WHATSAPP_PRODUCTION_DISPATCH: 'true',
    WHATSAPP_TARGET: '91XXXXXXXXXX',
    NEXGUARD_TEST_MODE: 'false',
  });
  const errors = validateConfig(cfg);
  assert.ok(errors.length >= 1);
});

test('formatIncidentMessage produces exact NexGuard emergency layout', () => {
  const text = formatIncidentMessage({
    incident_id: 'NG-00001',
    camera_id: 'CAM-01',
    camera_location: 'Highway Gate 3',
    confidence: 0.94,
    timestamp: '2026-12-10 17:30:00',
  });
  assert.ok(text.includes('NEXGUARD EMERGENCY ALERT'));
  assert.ok(text.includes('Incident: NG-00001'));
  assert.ok(text.includes('Camera: CAM-01'));
  assert.ok(text.includes('Location: Highway Gate 3'));
  assert.ok(text.includes('Confidence: 94%'));
  assert.ok(text.includes('Timestamp: 2026-12-10 17:30:00'));
});

test('WhatsAppSessionManager tracks QR, authentication, ready, and disconnect states', async () => {
  const tmpDir = fs.mkdtempSync(path.join(os.tmpdir(), 'ng-wa-unit-'));
  let fakeClient = null;
  class FakeClient extends EventEmitter {
    async initialize() {
      this.emit('qr', 'FAKE_QR_PAYLOAD');
    }
    async destroy() {}
  }
  class FakeLocalAuth {
    constructor(opts) {
      this.opts = opts;
    }
  }

  let qrPrinted = null;
  const mgr = new WhatsAppSessionManager(
    { sessionDir: tmpDir, testMode: false, reconnectDelayMs: 60000 },
    {
      output: { log() {}, warn() {}, error() {} },
      qrGenerator: {
        generate(qr) {
          qrPrinted = qr;
        },
      },
      wwebjs: { Client: FakeClient, LocalAuth: FakeLocalAuth },
    }
  );

  await mgr.start();
  fakeClient = mgr.client;
  assert.equal(qrPrinted, 'FAKE_QR_PAYLOAD');
  assert.equal(mgr.state, 'waiting_qr');
  assert.equal(mgr.ready, false);

  fakeClient.emit('authenticated');
  assert.equal(mgr.state, 'authenticated');
  assert.equal(mgr.authenticated, true);

  fakeClient.emit('ready');
  assert.equal(mgr.state, 'ready');
  assert.equal(mgr.ready, true);

  fakeClient.emit('disconnected', 'network_lost');
  assert.equal(mgr.state, 'disconnected');
  assert.equal(mgr.ready, false);

  await mgr.stop();
  fs.rmSync(tmpDir, { recursive: true, force: true });
});
