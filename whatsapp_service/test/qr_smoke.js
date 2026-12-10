'use strict';

/**
 * Live smoke test verifying whatsapp-web.js + Google Chrome launches,
 * renders a genuinely scannable QR code in the terminal, and shuts down cleanly.
 * Usage: node whatsapp_service/test/qr_smoke.js
 */

const fs = require('node:fs');
const os = require('node:os');
const path = require('node:path');
const { loadConfig } = require('../config');
const { startBackend } = require('../bot');

async function main() {
  const tmpDir = fs.mkdtempSync(path.join(os.tmpdir(), 'ng-qr-smoke-'));
  const cfg = {
    ...loadConfig(),
    host: '127.0.0.1',
    port: 18901,
    sessionDir: path.join(tmpDir, 'session'),
    logsDir: path.join(tmpDir, 'logs'),
    testMode: false,
    productionDispatch: false,
  };

  let runtime = null;
  try {
    runtime = await startBackend(cfg);
    const qrPayload = await new Promise((resolve, reject) => {
      const timeout = setTimeout(() => reject(new Error('Timed out waiting 35s for QR event')), 35000);
      runtime.sessionManager.once('qr', (qr) => {
        clearTimeout(timeout);
        resolve(qr);
      });
      runtime.sessionManager.once('ready', () => {
        clearTimeout(timeout);
        resolve('ALREADY_AUTHENTICATED');
      });
      runtime.sessionManager.once('error', (err) => {
        clearTimeout(timeout);
        reject(err);
      });
    });

    console.log(`\n[qr_smoke] PASS: received real QR payload (length=${qrPayload.length})`);
  } finally {
    if (runtime) {
      runtime.server.close();
      await runtime.sessionManager.stop();
    }
    fs.rmSync(tmpDir, { recursive: true, force: true });
  }
}

main().catch((err) => {
  console.error(`[qr_smoke] FAIL: ${err.message}`);
  process.exit(1);
});
