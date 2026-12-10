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
