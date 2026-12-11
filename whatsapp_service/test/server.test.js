'use strict';

const test = require('node:test');
const assert = require('node:assert/strict');
const fs = require('node:fs');
const os = require('node:os');
const path = require('node:path');

const { createServer } = require('../bot');
const { EmergencyDispatcher } = require('../dispatcher');

function makeTempConfig(overrides = {}) {
  const base = fs.mkdtempSync(path.join(os.tmpdir(), 'ng-wa-srv-'));
  return {
    base,
    config: {
      host: '127.0.0.1',
      port: 0,
      apiKey: 'secret-test-key',
      target: '919876543210',
      sessionDir: path.join(base, 'session'),
      logsDir: path.join(base, 'logs'),
      testMode: false,
      productionDispatch: true,
      maxImageBytes: 1024 * 1024,
      ackTimeoutMs: 100,
      ...overrides,
    },
  };
}

async function startTestApp(sessionManager, transport, configOverrides = {}) {
  const { base, config } = makeTempConfig(configOverrides);
  const dispatcher = new EmergencyDispatcher({
    config,
    sessionManager,
    transport,
    logger: { info() {}, warn() {}, error() {} },
  });
  const app = createServer({ config, sessionManager, dispatcher });
  const server = await new Promise((resolve) => {
    const srv = app.listen(0, '127.0.0.1', () => resolve(srv));
  });
  const port = server.address().port;
  return {
    baseUrl: `http://127.0.0.1:${port}`,
    config,
    dispatcher,
    close: async () => {
      await new Promise((r) => server.close(r));
      fs.rmSync(base, { recursive: true, force: true });
    },
  };
}

test('IPC server rejects unauthorized requests and retains incidents when disconnected', async () => {
  const session = { state: 'DISCONNECTED', ready: false, authenticated: false, lastError: null };
  const fakeTransport = { async sendAlert() { throw new Error('should not send'); } };
  const ctx = await startTestApp(session, fakeTransport);
  try {
    const healthRes = await fetch(`${ctx.baseUrl}/health`);
    assert.equal(healthRes.status, 200);
    const health = await healthRes.json();
    assert.equal(health.ready, false);

    const unauth = await fetch(`${ctx.baseUrl}/dispatch`, {
      method: 'POST',
      headers: { 'content-type': 'application/json' },
      body: JSON.stringify({ incident_id: 'NG-00001', confidence: 0.9 }),
    });
    assert.equal(unauth.status, 401);

    const discRes = await fetch(`${ctx.baseUrl}/dispatch`, {
      method: 'POST',
      headers: { 'content-type': 'application/json', 'x-api-key': 'secret-test-key' },
      body: JSON.stringify({
        incident_id: 'NG-00001',
        camera_id: 'CAM-01',
        camera_location: 'North Gate',
        confidence: 0.94,
        timestamp: '2026-12-10 17:30:00',
      }),
    });
    assert.equal(discRes.status, 503);
    const discBody = await discRes.json();
    assert.equal(discBody.code, 'WHATSAPP_DISCONNECTED');
    assert.equal(ctx.dispatcher.pendingCount(), 1);
  } finally {
    await ctx.close();
  }
});

test('IPC server dispatches multipart image alert and deduplicates repeat incident', async () => {
  const session = { state: 'READY', ready: true, authenticated: true, lastError: null };
  const sentCalls = [];
  const fakeTransport = {
    async sendAlert(args) {
      sentCalls.push(args);
      return { provider: 'mock', recipient_chat_id: '919876543210@c.us', message_id: 'msg-123', ack: 1, delivery_confirmed: true };
    },
  };
  const ctx = await startTestApp(session, fakeTransport);
  try {
    const form = new FormData();
    form.set('incident_id', 'NG-00002');
    form.set('camera_id', 'CAM-01');
    form.set('camera_location', 'Main Junction');
    form.set('confidence', '0.94');
    form.set('timestamp', '2026-12-10 17:31:00');
    form.set('image', new Blob([Buffer.from([0xff, 0xd8, 0xff, 0xd9])], { type: 'image/jpeg' }), 'snap.jpg');

    const res1 = await fetch(`${ctx.baseUrl}/dispatch`, {
      method: 'POST',
      headers: { 'x-api-key': 'secret-test-key' },
      body: form,
    });
    assert.equal(res1.status, 200);
    const body1 = await res1.json();
    assert.equal(body1.status, 'sent');
    assert.equal(body1.has_image, true);
    assert.equal(sentCalls.length, 1);

    // Duplicate incident_id should be deduplicated and not re-sent
    const res2 = await fetch(`${ctx.baseUrl}/dispatch`, {
      method: 'POST',
      headers: { 'content-type': 'application/json', 'x-api-key': 'secret-test-key' },
      body: JSON.stringify({
        incident_id: 'NG-00002',
        camera_id: 'CAM-01',
        camera_location: 'Main Junction',
        confidence: 0.94,
      }),
    });
    assert.equal(res2.status, 200);
    const body2 = await res2.json();
    assert.equal(body2.status, 'duplicate');
    assert.equal(sentCalls.length, 1);
  } finally {
    await ctx.close();
  }
});

test('WhatsAppWebTransport validates recipient via getNumberId and reports failures cleanly', async () => {
  const { WhatsAppWebTransport } = require('../dispatcher');
  const { EventEmitter } = require('node:events');

  const fakeClient = new EventEmitter();
  fakeClient.getNumberId = async (digits) => (digits === '919591152862' ? { _serialized: '919591152862@c.us' } : null);
  fakeClient.sendMessage = async (chatId, media, opts) => {
    fakeClient.lastCall = { chatId, media, opts };
    return { id: { _serialized: 'true_919591152862@c.us_ABC' } };
  };

  const session = { ready: true, state: 'READY', client: fakeClient };
  const transport = new WhatsAppWebTransport(session, { ackTimeoutMs: 50 }, {
    MessageMedia: class {
      constructor(mime, data, name) {
        this.mime = mime;
        this.data = data;
        this.name = name;
      }
    },
  });

  // Unregistered recipient fails with UNREGISTERED_RECIPIENT
  await assert.rejects(
    () => transport.sendAlert({ digits: '910000000000', chatId: '910000000000@c.us', caption: 'test' }),
    (err) => err.code === 'UNREGISTERED_RECIPIENT'
  );

  // Registered recipient succeeds with image Media
  const res = await transport.sendAlert({
    digits: '919591152862',
    chatId: '919591152862@c.us',
    caption: 'NEXGUARD — ACCIDENT ALERT',
    imageBuffer: Buffer.from([0xff, 0xd8, 0xff, 0xd9]),
    imageMime: 'image/jpeg',
    imageName: 'snap.jpg',
  });
  assert.equal(res.recipient_chat_id, '919591152862@c.us');
  assert.equal(res.message_id, 'true_919591152862@c.us_ABC');
  assert.equal(fakeClient.lastCall.chatId, '919591152862@c.us');
});

test('EmergencyDispatcher durable queue persists snapshots across restarts and flushes on READY', async () => {
  const { config, base } = makeTempConfig({ target: '9591152862', maxRetryAttempts: 3 });
  const session = { state: 'AUTHENTICATED', ready: false, authenticated: true };
  let sends = 0;
  const transport1 = {
    async sendAlert() {
      throw new Error('should not send while not READY');
    },
  };
  const d1 = new EmergencyDispatcher({
    config,
    sessionManager: session,
    transport: transport1,
    logger: { info() {}, warn() {}, error() {} },
  });

  await assert.rejects(
    () =>
      d1.dispatch(
        {
          incident_id: 'NG-00991',
          camera_id: 'CAM-01',
          camera_location: 'Test Junction',
          confidence: 0.91,
          timestamp: '2026-12-10 18:00:00',
        },
        { imageBuffer: Buffer.from([0xff, 0xd8, 0xff, 0xd9]) }
      ),
    (err) => err.code === 'WHATSAPP_DISCONNECTED'
  );

  assert.equal(d1.pendingCount(), 1);
  const pendingRaw = JSON.parse(fs.readFileSync(path.join(config.sessionDir, 'pending_incidents.json'), 'utf8'));
  assert.equal(pendingRaw[0].incident_id, 'NG-00991');
  assert.equal(pendingRaw[0].recipient, '919591152862');
  assert.equal(pendingRaw[0].dispatch_status, 'QUEUED');
  assert.equal(pendingRaw[0].attempt_count, 1);
  assert.ok(fs.existsSync(pendingRaw[0].snapshot_path));

  // Simulate process restart with READY session
  const session2 = { state: 'READY', ready: true, authenticated: true };
  const transport2 = {
    async sendAlert(args) {
      sends += 1;
      assert.ok(fs.existsSync(args.imagePath));
      return {
        provider: 'mock',
        recipient_chat_id: args.chatId,
        message_id: 'true_919591152862@c.us_REPLAY',
        ack: 1,
        delivery_confirmed: true,
        dispatch_status: 'DELIVERED',
      };
    },
  };
  const d2 = new EmergencyDispatcher({
    config,
    sessionManager: session2,
    transport: transport2,
    logger: { info() {}, warn() {}, error() {} },
  });
  const flushRes = await d2.flushPending(true);
  assert.equal(flushRes.flushed, 1);
  assert.equal(flushRes.remaining, 0);
  assert.equal(sends, 1);

  fs.rmSync(base, { recursive: true, force: true });
});

test('WhatsAppWebTransport rejects missing explicit snapshot path with MISSING_EVIDENCE_IMAGE', async () => {
  const { WhatsAppWebTransport } = require('../dispatcher');
  const fakeClient = {
    getNumberId: async () => ({ _serialized: '919591152862@c.us' }),
    sendMessage: async () => ({ id: { _serialized: 'should-not-send' } }),
    on() {},
  };
  const transport = new WhatsAppWebTransport(
    { ready: true, state: 'READY', client: fakeClient },
    { ackTimeoutMs: 10, logger: { info() {} } }
  );
  await assert.rejects(
    () =>
      transport.sendAlert({
        digits: '919591152862',
        chatId: '919591152862@c.us',
        caption: 'test',
        imagePath: '/tmp/definitely-missing-snapshot-99999.jpg',
      }),
    (err) => err.code === 'MISSING_EVIDENCE_IMAGE'
  );
});

test('EmergencyDispatcher flushPending handles legacy pending items without message_payload and logs errors without infinite tight loops', async () => {
  const { config, base } = makeTempConfig({ target: '9591152862', maxRetryAttempts: 2 });
  fs.mkdirSync(config.sessionDir, { recursive: true });
  fs.writeFileSync(
    path.join(config.sessionDir, 'pending_incidents.json'),
    JSON.stringify([
      {
        incident_id: 'NG-LEGACY-1',
        camera_id: 'CAM-01',
        camera_location: 'Legacy Junction',
        confidence: 0.88,
        timestamp: '2026-12-10 13:49:48',
      },
    ]),
    'utf8'
  );

  let sentPayload = null;
  const d = new EmergencyDispatcher({
    config,
    sessionManager: { state: 'READY', ready: true, authenticated: true },
    transport: {
      async sendAlert(args) {
        sentPayload = args;
        return { provider: 'mock', recipient_chat_id: args.chatId, message_id: 'msg-legacy-1', ack: 1, delivery_confirmed: true, dispatch_status: 'DELIVERED' };
      },
    },
    logger: { info() {}, warn() {}, error() {} },
  });

  const res = await d.flushPending(false);
  assert.equal(res.flushed, 1);
  assert.equal(res.remaining, 0);
  assert.ok(sentPayload.caption.includes('NG-LEGACY-1'));
  assert.ok(sentPayload.caption.includes('88%'));
  fs.rmSync(base, { recursive: true, force: true });
});

test('EmergencyDispatcher prioritizes CRITICAL/HIGH incidents and sends single deduplicated escalation', async () => {
  const { config, base } = makeTempConfig({ target: '9591152862', maxRetryAttempts: 3 });
  const sentOrder = [];
  const session = { state: 'DISCONNECTED', ready: false, authenticated: true };
  const transport = {
    async sendAlert(args) {
      sentOrder.push(args.caption);
      return {
        provider: 'mock',
        recipient_chat_id: args.chatId,
        message_id: `msg-${sentOrder.length}`,
        ack: 1,
        delivery_confirmed: true,
        dispatch_status: 'DELIVERED',
      };
    },
  };
  const d = new EmergencyDispatcher({
    config,
    sessionManager: session,
    transport,
    logger: { info() {}, warn() {}, error() {} },
  });

  // Queue LOW first, CRITICAL second while disconnected
  await assert.rejects(() =>
    d.dispatch({ incident_id: 'NG-PRIO-1', severity: 'LOW', confidence: 0.66, camera_id: 'CAM-1', timestamp: '2026-12-10 21:00:00' })
  );
  await assert.rejects(() =>
    d.dispatch({ incident_id: 'NG-PRIO-2', severity: 'CRITICAL', confidence: 0.95, camera_id: 'CAM-1', timestamp: '2026-12-10 21:00:01' })
  );

  session.state = 'READY';
  session.ready = true;
  const flushed = await d.flushPending(true);
  assert.equal(flushed.flushed, 2);
  assert.ok(sentOrder[0].includes('NG-PRIO-2')); // CRITICAL sent before LOW
  assert.ok(sentOrder[1].includes('NG-PRIO-1'));

  // Escalation MODERATE -> CRITICAL sends once and deduplicates repeat escalation
  const rInit = await d.dispatch({ incident_id: 'NG-ESC-9', severity: 'MODERATE', confidence: 0.78, camera_id: 'CAM-1', timestamp: '2026-12-10 21:05:00' });
  assert.equal(rInit.status, 'sent');
  const rEsc1 = await d.dispatch({
    incident_id: 'NG-ESC-9',
    severity: 'CRITICAL',
    previous_severity: 'MODERATE',
    is_escalation: true,
    dispatch_key: 'NG-ESC-9:ESCALATION:CRITICAL',
    confidence: 0.95,
    camera_id: 'CAM-1',
    timestamp: '2026-12-10 21:05:05',
  });
  assert.equal(rEsc1.status, 'sent');
  const rEscDup = await d.dispatch({
    incident_id: 'NG-ESC-9',
    severity: 'CRITICAL',
    previous_severity: 'MODERATE',
    is_escalation: true,
    dispatch_key: 'NG-ESC-9:ESCALATION:CRITICAL',
    confidence: 0.95,
    camera_id: 'CAM-1',
    timestamp: '2026-12-10 21:05:06',
  });
  assert.equal(rEscDup.status, 'duplicate');
  assert.equal(sentOrder.length, 4);

  fs.rmSync(base, { recursive: true, force: true });
});

test('EmergencyDispatcher routes Judge Demo safely by default and supports authorized demoTarget override', async () => {
  const { config, base } = makeTempConfig({ target: '919591152862', demoAllowLive: false, demoTarget: '' });
  let liveCalls = 0;
  const dSafe = new EmergencyDispatcher({
    config,
    sessionManager: { state: 'READY', ready: true, authenticated: true },
    transport: {
      async sendAlert() {
        liveCalls += 1;
        return { provider: 'mock', message_id: 'live-1' };
      },
    },
    logger: { info() {}, warn() {}, error() {} },
  });

  const safeRes = await dSafe.dispatch(
    {
      incident_id: 'NG-DEMO-SAFE-1',
      severity: 'HIGH',
      is_demo_scenario: true,
      scenario_id: 'DEMO-HIGH-03',
      footage_type: 'synthetic',
      confidence: 0.08,
      camera_id: 'CAM-01',
      timestamp: '2026-12-11 22:00:00',
    },
    { imageBuffer: Buffer.from([0xff, 0xd8, 0xff, 0xd9]) }
  );
  assert.equal(safeRes.status, 'simulated');
  assert.equal(safeRes.dispatch_status, 'DEMO_SAFE');
  assert.equal(safeRes.has_image, true);
  assert.equal(liveCalls, 0);

  // Authorized demoTarget routes through live transport cleanly
  const cfgAuth = makeTempConfig({ target: '919591152862', demoTarget: '919591152862', demoAllowLive: false });
  let capturedDigits = null;
  const dAuth = new EmergencyDispatcher({
    config: cfgAuth.config,
    sessionManager: { state: 'READY', ready: true, authenticated: true },
    transport: {
      async sendAlert(args) {
        capturedDigits = args.digits;
        return { provider: 'mock', recipient_chat_id: '919591152862@c.us', message_id: 'demo-live-1', ack: 1, delivery_confirmed: true, dispatch_status: 'DELIVERED' };
      },
    },
    logger: { info() {}, warn() {}, error() {} },
  });
  const authRes = await dAuth.dispatch({
    incident_id: 'NG-DEMO-AUTH-1',
    severity: 'MODERATE',
    is_demo_scenario: true,
    scenario_id: 'DEMO-MOD-02',
    confidence: 0.11,
    camera_id: 'CAM-01',
    timestamp: '2026-12-11 22:00:05',
  });
  assert.equal(authRes.status, 'sent');
  assert.equal(capturedDigits, '919591152862');

  fs.rmSync(base, { recursive: true, force: true });
  fs.rmSync(cfgAuth.base, { recursive: true, force: true });
});
