'use strict';

const test = require('node:test');
const assert = require('node:assert/strict');
const { EventEmitter } = require('node:events');
const fs = require('node:fs');
const os = require('node:os');
const path = require('node:path');

const { loadConfig, validateConfig, validateRecipient, normalizeRecipient, formatInternationalPhone } = require('../config');
const { formatIncidentMessage } = require('../formatter');
const { WhatsAppSessionManager } = require('../qr_auth');

test('validateRecipient accepts digits, normalizes Indian 10-digit numbers, and rejects placeholder', () => {
  assert.equal(validateRecipient('91XXXXXXXXXX').valid, false);
  assert.equal(validateRecipient('abc').valid, false);
  assert.equal(normalizeRecipient('9591152862'), '919591152862');
  assert.equal(formatInternationalPhone('9591152862'), '+919591152862');
  const ok = validateRecipient(normalizeRecipient('9591152862'));
  assert.equal(ok.valid, true);
  assert.equal(ok.chatId, '919591152862@c.us');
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
    incident_id: 'NG-00012',
    camera_id: 'CAM-01',
    involved_track_ids: [7],
    camera_location: 'Highway Gate 3',
    confidence: 0.94,
    damage_assessment: 'Major visible damage',
    timestamp: '2026-12-10 17:30:00',
  });
  assert.ok(text.includes('NEXGUARD — ACCIDENT ALERT'));
  assert.ok(text.includes('An accident has been detected.'));
  assert.ok(text.includes('Incident ID: NG-00012'));
  assert.ok(text.includes('Camera ID: CAM-01'));
  assert.ok(text.includes('Vehicle Track ID: 07'));
  assert.ok(text.includes('Accident Confidence: 94%'));
  assert.ok(text.includes('Damage Assessment: Major visible damage'));
  assert.ok(text.includes('Location: Highway Gate 3'));
  assert.ok(text.includes('Timestamp: 2026-12-10 17:30:00'));
  assert.ok(text.includes('Evidence: Accident snapshot attached.'));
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
  assert.equal(mgr.state, 'QR_REQUIRED');
  assert.equal(mgr.ready, false);

  fakeClient.emit('authenticated');
  assert.equal(mgr.state, 'AUTHENTICATED');
  assert.equal(mgr.authenticated, true);
  assert.equal(mgr.ready, false);

  fakeClient.emit('ready');
  assert.equal(mgr.state, 'READY');
  assert.equal(mgr.ready, true);

  fakeClient.emit('disconnected', 'network_lost');
  assert.equal(mgr.state, 'DISCONNECTED');
  assert.equal(mgr.ready, false);

  await mgr.stop();
  fs.rmSync(tmpDir, { recursive: true, force: true });
});

test('WhatsAppSessionManager sets AUTH_FAILURE and recovers from stalled AUTHENTICATED via watchdog', async () => {
  const tmpDir = fs.mkdtempSync(path.join(os.tmpdir(), 'ng-wa-watchdog-'));
  let initCount = 0;
  class FakeClient extends EventEmitter {
    async initialize() {
      initCount += 1;
      if (initCount === 1) {
        this.emit('authenticated');
      } else {
        this.emit('authenticated');
        this.emit('ready');
      }
    }
    async destroy() {}
  }
  class FakeLocalAuth {}

  const logs = [];
  const mgr = new WhatsAppSessionManager(
    { sessionDir: tmpDir, testMode: false, reconnectDelayMs: 50, readyTimeoutMs: 40 },
    {
      output: { log: (m) => logs.push(m), warn: (m) => logs.push(m), error: (m) => logs.push(m) },
      qrGenerator: { generate() {} },
      wwebjs: { Client: FakeClient, LocalAuth: FakeLocalAuth },
    }
  );

  await mgr.start();
  assert.equal(mgr.state, 'AUTHENTICATED');
  await new Promise((r) => setTimeout(r, 400));
  assert.equal(mgr.state, 'READY');
  assert.equal(mgr.ready, true);
  assert.ok(logs.some((l) => String(l).includes('[WHATSAPP ERROR]')));

  mgr.client.emit('auth_failure', 'session_revoked');
  assert.equal(mgr.state, 'AUTH_FAILURE');
  assert.equal(mgr.ready, false);

  await mgr.stop();
  fs.rmSync(tmpDir, { recursive: true, force: true });
});

test('formatIncidentMessage generates exact dynamic headers and fields for all 4 severity levels and escalations', () => {
  const cases = [
    ['LOW', 'NEXGUARD — LOW SEVERITY ACCIDENT ALERT', 'LEVEL 1 — LOW'],
    ['MODERATE', 'NEXGUARD — MODERATE ACCIDENT ALERT', 'LEVEL 2 — MODERATE'],
    ['HIGH', 'NEXGUARD — HIGH SEVERITY ACCIDENT ALERT', 'LEVEL 3 — HIGH'],
    ['CRITICAL', 'NEXGUARD — CRITICAL EMERGENCY ALERT', 'LEVEL 4 — CRITICAL'],
  ];
  for (const [sev, expectedHeader, expectedLabel] of cases) {
    const msg = formatIncidentMessage({
      incident_id: `NG-SEV-${sev}`,
      severity: sev,
      camera_id: 'CAM-02',
      camera_location: 'NH-44 Flyover',
      involved_track_ids: [3, 9],
      confidence: 0.86,
      severity_confidence: 0.79,
      damage_assessment: 'Major visible damage',
      damage_confidence: 0.81,
      timestamp: '2026-12-10 21:15:00',
    });
    assert.ok(msg.startsWith(expectedHeader));
    assert.ok(msg.includes(`Severity Level: ${expectedLabel}`));
    assert.ok(msg.includes('Accident Confidence: 86%'));
    assert.ok(msg.includes('Severity Confidence: 79%'));
    assert.ok(msg.includes('Damage Assessment: Major visible damage (81%)'));
    assert.ok(msg.includes('Action: '));
  }

  const escMsg = formatIncidentMessage({
    incident_id: 'NG-ESC-1',
    severity: 'CRITICAL',
    previous_severity: 'MODERATE',
    is_escalation: true,
    camera_id: 'CAM-01',
    camera_location: 'Main Rd',
    involved_track_ids: [2, 5, 7],
    confidence: 0.94,
    severity_confidence: 0.91,
    damage_assessment: 'Severe visible damage',
    timestamp: '2026-12-10 21:20:00',
  });
  assert.ok(escMsg.includes('SEVERITY ESCALATION: Incident upgraded from MODERATE to CRITICAL.'));
});

test('formatIncidentMessage formats Judge Demo REAL CCTV headers with separated AI vs human-reviewed labels', () => {
  for (const [sev, hdr] of [
    ['LOW', 'NEXGUARD LOW SEVERITY ALERT'],
    ['MODERATE', 'NEXGUARD MODERATE ACCIDENT ALERT'],
    ['HIGH', 'NEXGUARD HIGH SEVERITY EMERGENCY ALERT'],
  ]) {
    const out = formatIncidentMessage({
      incident_id: `NG-CCTV-${sev}`,
      severity: sev,
      is_demo_scenario: true,
      scenario_id: `CCTV-${sev}-01`,
      footage_type: 'REAL',
      ai_prediction_severity: 'MODERATE',
      human_reviewed_label: sev,
      prediction_agreement: sev === 'MODERATE' ? 'MATCH' : 'PARTIAL_MATCH',
      source_license: 'Public domain',
      camera_id: 'CAM-01',
      involved_track_ids: [8],
      confidence: 0.78,
      damage_assessment: 'UNKNOWN',
      timestamp: '2026-12-12 18:00:00',
    });
    assert.ok(out.startsWith(hdr));
    assert.ok(out.includes('[JUDGE DEMO — REAL FOOTAGE | Scenario: CCTV-'));
    assert.ok(out.includes('AI Prediction: MODERATE'));
    assert.ok(out.includes(`Human-Reviewed Label: ${sev}`));
    assert.ok(out.includes('Source License: Public domain'));
    assert.ok(out.includes('Accident Confidence: 78%'));
  }
});

