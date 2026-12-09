'use strict';

const fs = require('node:fs');
const path = require('node:path');
const express = require('express');
const multer = require('multer');
const { requireApiKey } = require('./security');
const { formatIncident } = require('./formatter');

const INCIDENT_ID = /^NG-\d{5,}$/;

function createServer({ config, client, ledger, logger = console }) {
  if (!config || !client || !ledger) throw new Error('config, client and ledger are required');
  const app = express();
  app.disable('x-powered-by');
  app.use(express.json({ limit: '64kb' }));
  const upload = multer({
    storage: multer.memoryStorage(),
    limits: { fileSize: config.maxImageBytes, files: 1, fields: 4 },
  });

  app.get('/', (req, res) => {
    res.json({ service: 'nexguard-whatsapp', version: '2.0.0', dry_run: config.dryRun });
  });

  app.get('/health', (req, res) => {
    const status = client.getStatus();
    res.json({
      ok: true,
      service: 'nexguard-whatsapp',
      ...status,
      ack_timeout_ms: config.ackTimeoutMs,
    });
  });

  app.post('/dispatch', requireApiKey(config.apiKey), upload.single('snapshot'), async (req, res) => {
    let snapshotPath = null;
    try {
      if (!req.body || typeof req.body.payload !== 'string') {
        res.status(400).json({ ok: false, error: 'multipart field payload is required' });
        return;
      }
      let payload;
      try {
        payload = JSON.parse(req.body.payload);
      } catch (error) {
        res.status(400).json({ ok: false, error: `payload is not valid JSON: ${error.message}` });
        return;
      }
      if (!payload || typeof payload !== 'object' || !INCIDENT_ID.test(String(payload.incident_id || ''))) {
        res.status(400).json({ ok: false, error: 'invalid incident_id; expected NG-XXXXX' });
        return;
      }
      try {
        formatIncident(payload);
      } catch (error) {
        res.status(400).json({ ok: false, error: error.message });
        return;
      }

      const existing = ledger.get(payload.incident_id);
      if (existing && (existing.delivered || ['accepted', 'sent', 'delivered'].includes(existing.status))) {
        res.json({
          ok: true,
          duplicate: true,
          status: existing.status || 'delivered',
          message_id: existing.messageId || null,
          ack: existing.ack || 0,
          delivered: Boolean(existing.delivered),
        });
        return;
      }

      if (req.file && req.file.buffer && req.file.buffer.length) {
        snapshotPath = writeSnapshot(config, payload.incident_id, req.file.buffer);
      }

      const result = await client.sendIncident(payload, snapshotPath);
      if (!result.dry_run) {
        ledger.record(payload.incident_id, {
          status: result.status,
          messageId: result.message_id,
          ack: result.ack,
          delivered: result.delivered,
        });
      }
      res.json({ ...result, duplicate: false });
    } catch (error) {
      const statusCode = error.statusCode || 500;
      logger.error(`[whatsapp] dispatch error: ${error.message}`);
      res.status(statusCode).json({ ok: false, error: error.message, code: error.code || 'INTERNAL' });
    } finally {
      if (snapshotPath) {
        fs.rm(snapshotPath, { force: true }, () => {});
      }
    }
  });

  app.use((error, req, res, next) => {
    if (error instanceof multer.MulterError) {
      const statusCode = error.code === 'LIMIT_FILE_SIZE' ? 413 : 400;
      res.status(statusCode).json({ ok: false, error: error.message, code: error.code });
      return;
    }
    logger.error(`[whatsapp] unhandled error: ${error.message}`);
    res.status(500).json({ ok: false, error: 'internal server error' });
  });

  return app;
}

function writeSnapshot(config, incidentId, buffer) {
  let extension = null;
  if (buffer.length >= 3 && buffer[0] === 0xff && buffer[1] === 0xd8 && buffer[2] === 0xff) extension = '.jpg';
  if (buffer.length >= 8 && buffer.subarray(0, 8).equals(Buffer.from([0x89, 0x50, 0x4e, 0x47, 0x0d, 0x0a, 0x1a, 0x0a]))) extension = '.png';
  if (!extension) throw Object.assign(new Error('snapshot is not a JPEG or PNG image'), { statusCode: 400 });
  const outbox = path.join(config.sessionDir, 'outbox');
  fs.mkdirSync(outbox, { recursive: true });
  const target = path.join(outbox, `${incidentId}${extension}`);
  fs.writeFileSync(target, buffer);
  return target;
}

module.exports = { createServer, writeSnapshot };
