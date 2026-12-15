'use strict';

const test = require('node:test');
const assert = require('node:assert/strict');
const fs = require('node:fs');
const os = require('node:os');
const path = require('node:path');

const { loadConfig, validateConfig, resolveSeverityRouting } = require('../config');
const { EmergencyDispatcher } = require('../dispatcher');
const { createServer } = require('../bot');

function makeTempSeverityConfig(overrides = {}) {
  const base = fs.mkdtempSync(path.join(os.tmpdir(), 'ng-wa-sev-route-'));
  const config = loadConfig({
    WHATSAPP_IPC_HOST: '127.0.0.1',
    WHATSAPP_IPC_PORT: '0',
    WHATSAPP_API_KEY: 'sev-test-key',
    WHATSAPP_TARGET: '919591152862',
    WHATSAPP_LOW_TARGET: '919380844493',
    WHATSAPP_MODERATE_TARGET: '919448186093',
    WHATSAPP_HIGH_TARGET: '919591152862',
    WHATSAPP_SESSION_DIR: path.join(base, 'session'),
    LOGS_DIR: path.join(base, 'logs'),
    WHATSAPP_PRODUCTION_DISPATCH: 'true',
    NEXGUARD_TEST_MODE: 'false',
    WHATSAPP_ACK_TIMEOUT_MS: '50',
  });
  return { base, config: { ...config, ...overrides } };
}

test('validateConfig validates LOW, MODERATE, and HIGH recipients independently', () => {
  const baseEnv = {
    WHATSAPP_PRODUCTION_DISPATCH: 'true',
    NEXGUARD_TEST_MODE: 'false',
    WHATSAPP_TARGET: '919591152862',
    WHATSAPP_LOW_TARGET: '919380844493',
    WHATSAPP_MODERATE_TARGET: '919448186093',
    WHATSAPP_HIGH_TARGET: '919591152862',
  };
  assert.deepEqual(validateConfig(loadConfig(baseEnv)), []);

  for (const [envKey, val] of [
    ['WHATSAPP_LOW_TARGET', '91XXXXXXXXXX'],
    ['WHATSAPP_MODERATE_TARGET', 'invalid'],
    ['WHATSAPP_HIGH_TARGET', ''],
  ]) {
    const errs = validateConfig(loadConfig({ ...baseEnv, [envKey]: val }));
    assert.ok(errs.some((msg) => msg.includes(envKey)), `Expected error mentioning ${envKey}, got ${JSON.stringify(errs)}`);
  }
});

test('resolveSeverityRouting maps LOW, MODERATE, HIGH/CRITICAL and holds UNKNOWN for review', () => {
  const { base, config } = makeTempSeverityConfig();
  try {
    const low = resolveSeverityRouting('LOW', config);
    assert.equal(low.routable, true);
    assert.equal(low.target, '919380844493');
    assert.equal(low.targetDisplay, '+919380844493');
    assert.equal(low.validation.chatId, '919380844493@c.us');

    const mod = resolveSeverityRouting('MODERATE', config);
    assert.equal(mod.routable, true);
    assert.equal(mod.target, '919448186093');
    assert.equal(mod.targetDisplay, '+919448186093');
    assert.equal(mod.validation.chatId, '919448186093@c.us');

    const high = resolveSeverityRouting('HIGH', config);
    assert.equal(high.routable, true);
    assert.equal(high.target, '919591152862');
    assert.equal(high.validation.chatId, '919591152862@c.us');

    const crit = resolveSeverityRouting('CRITICAL', config);
    assert.equal(crit.routable, true);
    assert.equal(crit.target, '919591152862');

    for (const nonConfirmed of ['UNKNOWN', 'SUSPECTED', '']) {
      const res = resolveSeverityRouting(nonConfirmed, config);
      assert.equal(res.routable, false);
      assert.equal(res.tier, 'UNKNOWN');
    }
  } finally {
    fs.rmSync(base, { recursive: true, force: true });
  }
});

test('EmergencyDispatcher routes LOW, MODERATE, HIGH independently and records UNKNOWN for review only', async () => {
  const { base, config } = makeTempSeverityConfig();
  const sentCalls = [];
  const session = { state: 'READY', ready: true, authenticated: true, lastError: null };
  const transport = {
    async sendAlert(args) {
      sentCalls.push(args);
      return {
        provider: 'mock-authorized-test',
        recipient_chat_id: args.chatId,
        message_id: `msg-${sentCalls.length}`,
        ack: 1,
        delivery_confirmed: true,
        dispatch_status: 'DELIVERED',
      };
    },
  };
  const dispatcher = new EmergencyDispatcher({ config, sessionManager: session, transport, logger: { info() {}, warn() {}, error() {} } });
  const app = createServer({ config, sessionManager: session, dispatcher });
  const server = await new Promise((resolve) => {
    const srv = app.listen(0, '127.0.0.1', () => resolve(srv));
  });
  const baseUrl = `http://127.0.0.1:${server.address().port}`;

  try {
    const healthRes = await fetch(`${baseUrl}/health`);
    const health = await healthRes.json();
    assert.deepEqual(health.severity_targets, {
      LOW: '+919380844493',
      MODERATE: '+919448186093',
      HIGH: '+919591152862',
    });

    // 1. UNKNOWN must NEVER dispatch an emergency message; record for review
    const unkRes = await fetch(`${baseUrl}/dispatch`, {
      method: 'POST',
      headers: { 'content-type': 'application/json', 'x-api-key': config.apiKey },
      body: JSON.stringify({
        incident_id: 'NG-UNK-1',
        severity: 'UNKNOWN',
        confidence: 0.41,
        camera_id: 'CAM-01',
        camera_location: 'Test Junction',
        timestamp: '2026-12-13 18:00:00',
      }),
    });
    assert.equal(unkRes.status, 200);
    const unkBody = await unkRes.json();
    assert.equal(unkBody.status, 'review_required');
    assert.equal(unkBody.dispatch_status, 'REVIEW_REQUIRED');
    assert.equal(unkBody.recipient, null);
    assert.equal(sentCalls.length, 0);
    assert.equal(dispatcher.reviewCount(), 1);

    // 2. LOW, MODERATE, HIGH each dispatch with image to distinct tier recipients
    const cases = [
      ['NG-LOW-1', 'LOW', '919380844493', 'NEXGUARD — LOW SEVERITY ACCIDENT ALERT'],
      ['NG-MOD-1', 'MODERATE', '919448186093', 'NEXGUARD — MODERATE ACCIDENT ALERT'],
      ['NG-HIGH-1', 'HIGH', '919591152862', 'NEXGUARD — HIGH SEVERITY ACCIDENT ALERT'],
    ];
    for (const [incId, sev, expectedDigits, expectedTitle] of cases) {
      const form = new FormData();
      form.set('incident_id', incId);
      form.set('severity', sev);
      form.set('camera_id', 'CAM-01');
      form.set('camera_location', 'Test Junction');
      form.set('confidence', '0.88');
      form.set('timestamp', '2026-12-13 18:01:00');
      form.set('image', new Blob([Buffer.from([0xff, 0xd8, 0xff, 0xd9])], { type: 'image/jpeg' }), `${incId}.jpg`);
      const res = await fetch(`${baseUrl}/dispatch`, {
        method: 'POST',
        headers: { 'x-api-key': config.apiKey },
        body: form,
      });
      assert.equal(res.status, 200);
      const body = await res.json();
      assert.equal(body.status, 'sent');
      assert.equal(body.recipient, expectedDigits);
      assert.equal(body.recipient_chat_id, `${expectedDigits}@c.us`);
      assert.equal(body.has_image, true);
      const sent = sentCalls[sentCalls.length - 1];
      assert.equal(sent.digits, expectedDigits);
      assert.equal(sent.chatId, `${expectedDigits}@c.us`);
      assert.ok(sent.caption.startsWith(expectedTitle));
      assert.ok(sent.imageBuffer.length > 0);
    }

    assert.equal(sentCalls.length, 3);
    const mapDisk = JSON.parse(fs.readFileSync(path.join(config.sessionDir, 'incident_recipients.json'), 'utf8'));
    assert.equal(mapDisk['NG-LOW-1'].current_recipient, '919380844493');
    assert.equal(mapDisk['NG-MOD-1'].current_recipient, '919448186093');
    assert.equal(mapDisk['NG-HIGH-1'].current_recipient, '919591152862');
    assert.equal(mapDisk['NG-UNK-1'].history[0].dispatch_status, 'REVIEW_REQUIRED');
  } finally {
    await new Promise((r) => server.close(r));
    fs.rmSync(base, { recursive: true, force: true });
  }
});

test('EmergencyDispatcher escalates LOW -> MODERATE -> HIGH preserving incident ID and deduplicating escalations', async () => {
  const { base, config } = makeTempSeverityConfig();
  const dispatched = [];
  const dispatcher = new EmergencyDispatcher({
    config,
    sessionManager: { state: 'READY', ready: true, authenticated: true },
    transport: {
      async sendAlert(args) {
        dispatched.push({ digits: args.digits, chatId: args.chatId, caption: args.caption });
        return {
          provider: 'mock-authorized-test',
          recipient_chat_id: args.chatId,
          message_id: `esc-${dispatched.length}`,
          ack: 1,
          delivery_confirmed: true,
          dispatch_status: 'DELIVERED',
        };
      },
    },
    logger: { info() {}, warn() {}, error() {} },
  });

  try {
    const rLow = await dispatcher.dispatch({
      incident_id: 'NG-ROUTE-ESC',
      severity: 'LOW',
      confidence: 0.72,
      camera_id: 'CAM-01',
      camera_location: 'Sector 2',
      timestamp: '2026-12-13 18:10:00',
    });
    assert.equal(rLow.status, 'sent');
    assert.equal(rLow.recipient, '919380844493');

    const rEscMod = await dispatcher.dispatch({
      incident_id: 'NG-ROUTE-ESC',
      severity: 'MODERATE',
      previous_severity: 'LOW',
      is_escalation: true,
      dispatch_key: 'NG-ROUTE-ESC:ESCALATION:MODERATE',
      confidence: 0.85,
      camera_id: 'CAM-01',
      camera_location: 'Sector 2',
      timestamp: '2026-12-13 18:10:03',
    });
    assert.equal(rEscMod.status, 'sent');
    assert.equal(rEscMod.recipient, '919448186093');

    // Duplicate MODERATE escalation must be suppressed
    const rEscModDup = await dispatcher.dispatch({
      incident_id: 'NG-ROUTE-ESC',
      severity: 'MODERATE',
      previous_severity: 'LOW',
      is_escalation: true,
      dispatch_key: 'NG-ROUTE-ESC:ESCALATION:MODERATE',
      confidence: 0.85,
      camera_id: 'CAM-01',
      camera_location: 'Sector 2',
      timestamp: '2026-12-13 18:10:04',
    });
    assert.equal(rEscModDup.status, 'duplicate');

    const rEscHigh = await dispatcher.dispatch({
      incident_id: 'NG-ROUTE-ESC',
      severity: 'HIGH',
      previous_severity: 'MODERATE',
      is_escalation: true,
      dispatch_key: 'NG-ROUTE-ESC:ESCALATION:HIGH',
      confidence: 0.94,
      camera_id: 'CAM-01',
      camera_location: 'Sector 2',
      timestamp: '2026-12-13 18:10:08',
    });
    assert.equal(rEscHigh.status, 'sent');
    assert.equal(rEscHigh.recipient, '919591152862');

    assert.equal(dispatched.length, 3);
    assert.deepEqual(
      dispatched.map((d) => d.digits),
      ['919380844493', '919448186093', '919591152862']
    );
    assert.ok(dispatched[1].caption.includes('NG-ROUTE-ESC'));
    assert.ok(dispatched[2].caption.includes('NG-ROUTE-ESC'));

    const mapping = dispatcher.getIncidentRecipientMapping('NG-ROUTE-ESC');
    assert.ok(mapping);
    assert.equal(mapping.initial_severity, 'LOW');
    assert.equal(mapping.current_severity, 'HIGH');
    assert.equal(mapping.current_recipient, '919591152862');
    assert.deepEqual(mapping.recipients_notified, ['919380844493', '919448186093', '919591152862']);
    assert.equal(mapping.history.length, 3);
  } finally {
    fs.rmSync(base, { recursive: true, force: true });
  }
});

test('EmergencyDispatcher preserves tier recipients across disconnect queue retry and safe simulation never fakes delivery', async () => {
  const { base, config } = makeTempSeverityConfig();
  const session = { state: 'DISCONNECTED', ready: false, authenticated: true };
  const flushedTargets = [];
  const dispatcher = new EmergencyDispatcher({
    config,
    sessionManager: session,
    transport: {
      async sendAlert(args) {
        flushedTargets.push({ digits: args.digits, caption: args.caption });
        return {
          provider: 'mock-authorized-test',
          recipient_chat_id: args.chatId,
          message_id: `rec-${flushedTargets.length}`,
          ack: 1,
          delivery_confirmed: true,
          dispatch_status: 'DELIVERED',
        };
      },
    },
    logger: { info() {}, warn() {}, error() {} },
  });

  // Safe simulation must report simulated, never sent
  const simConfig = makeTempSeverityConfig({ productionDispatch: false });
  const simDispatcher = new EmergencyDispatcher({
    config: simConfig.config,
    sessionManager: { state: 'READY', ready: true, authenticated: true },
    transport: { async sendAlert() { throw new Error('simulation must not hit transport'); } },
    logger: { info() {}, warn() {}, error() {} },
  });
  const simRes = await simDispatcher.dispatch({
    incident_id: 'NG-SIM-ROUTE',
    severity: 'MODERATE',
    confidence: 0.82,
    camera_id: 'CAM-01',
    timestamp: '2026-12-13 18:15:00',
  });
  assert.equal(simRes.status, 'simulated');
  assert.equal(simRes.dispatch_status, 'SIMULATED');
  assert.equal(simRes.recipient, '919448186093');
  fs.rmSync(simConfig.base, { recursive: true, force: true });

  try {
    await assert.rejects(
      () => dispatcher.dispatch({ incident_id: 'NG-Q-LOW', severity: 'LOW', confidence: 0.70, camera_id: 'CAM-1', timestamp: '2026-12-13 18:16:00' }),
      (err) => err.code === 'WHATSAPP_DISCONNECTED'
    );
    await assert.rejects(
      () => dispatcher.dispatch({ incident_id: 'NG-Q-MOD', severity: 'MODERATE', confidence: 0.82, camera_id: 'CAM-1', timestamp: '2026-12-13 18:16:01' }),
      (err) => err.code === 'WHATSAPP_DISCONNECTED'
    );
    assert.equal(dispatcher.pendingCount(), 2);

    session.state = 'READY';
    session.ready = true;
    const res = await dispatcher.flushPending(true);
    assert.equal(res.flushed, 2);
    assert.equal(res.remaining, 0);
    // MODERATE prioritized ahead of LOW with exact per-tier recipients
    assert.equal(flushedTargets[0].digits, '919448186093');
    assert.equal(flushedTargets[1].digits, '919380844493');
  } finally {
    fs.rmSync(base, { recursive: true, force: true });
  }
});

test('Demo scenarios dispatch live to LOW, MODERATE, and HIGH recipients when productionDispatch is enabled', async () => {
  const { base, config } = makeTempSeverityConfig();
  // Explicitly verify config derived without WHATSAPP_DEMO_ALLOW_LIVE follows productionDispatch=true
  assert.equal(config.demoAllowLive, true);

  const dispatches = [];
  const dispatcher = new EmergencyDispatcher({
    config,
    sessionManager: { state: 'READY', ready: true, authenticated: true },
    transport: {
      async sendAlert(args) {
        dispatches.push({ digits: args.digits, chatId: args.chatId, caption: args.caption });
        return {
          provider: 'mock-authorized-test',
          recipient_chat_id: args.chatId,
          message_id: `demo-live-${dispatches.length}`,
          ack: 1,
          delivery_confirmed: true,
          dispatch_status: 'DELIVERED',
        };
      },
    },
    logger: { info() {}, warn() {}, error() {} },
  });

  try {
    const scenarios = [
      ['NG-D-LOW', 'LOW', 'CCTV-LOW-01', '919380844493'],
      ['NG-D-MOD', 'MODERATE', 'CCTV-MOD-02', '919448186093'],
      ['NG-D-HIGH', 'HIGH', 'CCTV-HIGH-03', '919591152862'],
    ];
    for (const [id, sev, scenId, expectedDigits] of scenarios) {
      const res = await dispatcher.dispatch(
        {
          incident_id: id,
          severity: sev,
          is_demo_scenario: true,
          scenario_id: scenId,
          footage_type: 'REAL',
          confidence: 0.12,
          camera_id: 'CAM-01',
          camera_location: 'Main Road Junction',
          timestamp: '2026-12-13 18:54:00',
        },
        { imageBuffer: Buffer.from([0xff, 0xd8, 0xff, 0xd9]) }
      );
      assert.equal(res.status, 'sent');
      assert.equal(res.dispatch_status, 'DELIVERED');
      assert.equal(res.recipient, expectedDigits);
    }

    assert.deepEqual(
      dispatches.map((d) => d.digits),
      ['919380844493', '919448186093', '919591152862']
    );
  } finally {
    fs.rmSync(base, { recursive: true, force: true });
  }
});

test('EmergencyDispatcher routes HIGH severity to WHATSAPP_HIGH_TARGET even if payload carries a stale moderate target', async () => {
  const { base, config } = makeTempSeverityConfig();
  const sentCalls = [];
  const dispatcher = new EmergencyDispatcher({
    config,
    sessionManager: { state: 'READY', ready: true, authenticated: true },
    transport: {
      async sendAlert(args) {
        sentCalls.push({ digits: args.digits, chatId: args.chatId });
        return {
          provider: 'mock-authorized-test',
          recipient_chat_id: args.chatId,
          message_id: 'high-override-guard-1',
          ack: 1,
          delivery_confirmed: true,
          dispatch_status: 'DELIVERED',
        };
      },
    },
    logger: { info() {}, warn() {}, error() {} },
  });

  try {
    const res = await dispatcher.dispatch(
      {
        incident_id: 'NG-STALE-TGT',
        severity: 'HIGH',
        previous_severity: 'MODERATE',
        is_escalation: true,
        dispatch_key: 'NG-STALE-TGT:ESCALATION:HIGH',
        target: '919448186093', // stale MODERATE target must never divert HIGH alert
        confidence: 0.89,
        camera_id: 'CAM-01',
        camera_location: 'Main Road Junction',
        timestamp: '2026-12-15 19:45:00',
      },
      { imageBuffer: Buffer.from([0xff, 0xd8, 0xff, 0xd9]) }
    );
    assert.equal(res.status, 'sent');
    assert.equal(res.recipient, '919591152862');
    assert.equal(sentCalls.length, 1);
    assert.equal(sentCalls[0].digits, '919591152862');
  } finally {
    fs.rmSync(base, { recursive: true, force: true });
  }
});

test('EmergencyDispatcher refuses to guess or broadcast on missing/invalid severity and never notifies two recipients', async () => {
  const { base, config } = makeTempSeverityConfig();
  const sentCalls = [];
  const dispatcher = new EmergencyDispatcher({
    config,
    sessionManager: { state: 'READY', ready: true, authenticated: true },
    transport: {
      async sendAlert(args) {
        sentCalls.push(args.digits);
        return {
          provider: 'mock-authorized-test',
          recipient_chat_id: args.chatId,
          message_id: `single-${sentCalls.length}`,
          ack: 1,
          delivery_confirmed: true,
          dispatch_status: 'DELIVERED',
        };
      },
    },
    logger: { info() {}, warn() {}, error() {} },
  });

  try {
    const badInputs = ['', '   ', 'BOGUS_LEVEL', 'UNKNOWN'];
    for (let idx = 0; idx < badInputs.length; idx += 1) {
      const badSev = badInputs[idx];
      const r = await dispatcher.dispatch({
        incident_id: `NG-BAD-${idx}`,
        severity: badSev,
        confidence: 0.90,
        camera_id: 'CAM-01',
        timestamp: '2026-12-15 20:17:00',
      });
      assert.equal(r.status, 'review_required');
      assert.equal(r.recipient, null);
    }
    assert.equal(sentCalls.length, 0);

    // Valid MODERATE dispatches strictly once to MODERATE recipient
    const ok = await dispatcher.dispatch(
      {
        incident_id: 'NG-ONE-RECIP',
        severity: 'MODERATE',
        confidence: 0.85,
        camera_id: 'CAM-01',
        timestamp: '2026-12-15 20:17:10',
      },
      { imageBuffer: Buffer.from([0xff, 0xd8, 0xff, 0xd9]) }
    );
    assert.equal(ok.status, 'sent');
    assert.equal(ok.recipient, '919448186093');
    assert.deepEqual(sentCalls, ['919448186093']);
  } finally {
    fs.rmSync(base, { recursive: true, force: true });
  }
});


