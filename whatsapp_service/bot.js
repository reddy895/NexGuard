'use strict';

const crypto = require('node:crypto');
const path = require('node:path');
const express = require('express');
const multer = require('multer');
require('dotenv').config({ path: path.resolve(__dirname, '..', '.env') });

const { loadConfig, validateConfig } = require('./config');
const { WhatsAppSessionManager } = require('./qr_auth');
const { DispatchError, EmergencyDispatcher } = require('./dispatcher');

function safeKeyEqual(expected, provided) {
  if (!expected || !provided) return false;
  const a = Buffer.from(String(expected), 'utf8');
  const b = Buffer.from(String(provided), 'utf8');
  if (a.length !== b.length) return false;
  return crypto.timingSafeEqual(a, b);
}

function createServer({ config, sessionManager, dispatcher }) {
  const app = express();
  const upload = multer({
    storage: multer.memoryStorage(),
    limits: { fileSize: config.maxImageBytes },
  });

  app.use(express.json({ limit: '1mb' }));
  app.use((err, _req, res, next) => {
    if (err && err.type === 'entity.parse.failed') {
      return res.status(400).json({ error: 'Malformed JSON body', code: 'INVALID_JSON' });
    }
    return next(err);
  });

  const requireAuth = (req, res, next) => {
    const provided = req.header('x-api-key') || '';
    if (!safeKeyEqual(config.apiKey, provided)) {
      return res.status(401).json({ error: 'Unauthorized: invalid or missing X-API-Key' });
    }
    return next();
  };

  app.get('/health', (_req, res) => {
    res.json({
      status: 'ok',
      whatsapp_state: sessionManager.state,
      ready: Boolean(sessionManager.ready),
      authenticated: Boolean(sessionManager.authenticated),
      production_dispatch: Boolean(config.productionDispatch),
      test_mode: Boolean(config.testMode),
      target_configured: Boolean(config.target && !/x/i.test(config.target)),
      target_display: config.targetDisplay || config.target,
      severity_targets: {
        LOW: config.lowTargetDisplay || config.lowTarget || null,
        MODERATE: config.moderateTargetDisplay || config.moderateTarget || null,
        HIGH: config.highTargetDisplay || config.highTarget || null,
      },
      pending_incidents: dispatcher.pendingCount(),
      failed_incidents: typeof dispatcher.failedCount === 'function' ? dispatcher.failedCount() : 0,
      review_incidents: typeof dispatcher.reviewCount === 'function' ? dispatcher.reviewCount() : 0,
      last_error: sessionManager.lastError || null,
      last_ready_at: sessionManager.lastReadyAt || null,
      checked_at: new Date().toISOString(),
    });
  });

  app.get('/status', requireAuth, (_req, res) => {
    res.json({
      whatsapp_state: sessionManager.state,
      ready: Boolean(sessionManager.ready),
      authenticated: Boolean(sessionManager.authenticated),
      last_error: sessionManager.lastError,
      production_dispatch: Boolean(config.productionDispatch),
      test_mode: Boolean(config.testMode),
      target_configured: Boolean(config.target && !/x/i.test(config.target)),
      severity_targets: {
        LOW: config.lowTargetDisplay || config.lowTarget || null,
        MODERATE: config.moderateTargetDisplay || config.moderateTarget || null,
        HIGH: config.highTargetDisplay || config.highTarget || null,
      },
      pending_incidents: dispatcher.pendingCount(),
      failed_incidents: typeof dispatcher.failedCount === 'function' ? dispatcher.failedCount() : 0,
      review_incidents: typeof dispatcher.reviewCount === 'function' ? dispatcher.reviewCount() : 0,
    });
  });

  app.post('/dispatch', requireAuth, (req, res) => {
    upload.single('image')(req, res, async (uploadErr) => {
      if (uploadErr) {
        const status = uploadErr.code === 'LIMIT_FILE_SIZE' ? 413 : 400;
        return res.status(status).json({ error: uploadErr.message, code: uploadErr.code || 'UPLOAD_ERROR' });
      }

      try {
        const body = req.body || {};
        const incident = {
          incident_id: body.incident_id,
          camera_id: body.camera_id,
          camera_location: body.camera_location,
          confidence: body.confidence !== undefined ? Number(body.confidence) : undefined,
          damage_assessment: body.damage_assessment,
          damage_confidence: body.damage_confidence !== undefined ? Number(body.damage_confidence) : undefined,
          severity: body.severity,
          severity_level: body.severity_level !== undefined ? Number(body.severity_level) : undefined,
          severity_confidence: body.severity_confidence !== undefined ? Number(body.severity_confidence) : undefined,
          recommended_action: body.recommended_action,
          is_escalation: body.is_escalation === true || body.is_escalation === 'true',
          previous_severity: body.previous_severity,
          dispatch_key: body.dispatch_key,
          is_demo_scenario: body.is_demo_scenario === true || body.is_demo_scenario === 'true',
          scenario_id: body.scenario_id,
          footage_type: body.footage_type,
          vehicle_track_id: body.vehicle_track_id,
          involved_track_ids: body.involved_track_ids,
          timestamp: body.timestamp,
          target: body.target,
        };
        const attachment = req.file
          ? {
              imageBuffer: req.file.buffer,
              imageMime: req.file.mimetype,
              imageName: req.file.originalname,
            }
          : { imagePath: body.snapshot_path };

        const result = await dispatcher.dispatch(incident, attachment);
        return res.status(200).json(result);
      } catch (err) {
        if (err instanceof DispatchError) {
          return res.status(err.statusCode).json({ error: err.message, code: err.code });
        }
        return res.status(400).json({ error: err.message, code: 'BAD_REQUEST' });
      }
    });
  });

  return app;
}

async function startBackend(overrideConfig = null) {
  const config = overrideConfig || loadConfig();
  const errors = validateConfig(config);
  if (errors.length > 0) {
    throw new Error(`Invalid WhatsApp configuration:\n- ${errors.join('\n- ')}`);
  }

  const sessionManager = new WhatsAppSessionManager(config);
  const dispatcher = new EmergencyDispatcher({ config, sessionManager });
  sessionManager.on('ready', () => {
    dispatcher.flushPending(true).catch(() => {});
  });
  dispatcher.startQueueWorker(config.retryPollMs || 5000);
  const app = createServer({ config, sessionManager, dispatcher });

  const server = await new Promise((resolve, reject) => {
    const srv = app.listen(config.port, config.host, () => resolve(srv));
    srv.on('error', reject);
  });

  await sessionManager.start();
  return { config, server, sessionManager, dispatcher };
}

if (require.main === module) {
  let runtime = null;
  let shuttingDown = false;

  const shutdown = async (signal) => {
    if (shuttingDown) return;
    shuttingDown = true;
    console.log(`\n[whatsapp] ${signal} received, shutting down cleanly...`);
    if (runtime) {
      runtime.dispatcher.stopQueueWorker();
      runtime.server.close();
      await runtime.sessionManager.stop();
    }
    process.exit(0);
  };

  process.on('SIGINT', () => shutdown('SIGINT'));
  process.on('SIGTERM', () => shutdown('SIGTERM'));

  startBackend()
    .then((rt) => {
      runtime = rt;
    })
    .catch((err) => {
      console.error(`[whatsapp] Fatal startup error: ${err.message}`);
      process.exit(1);
    });
}

module.exports = {
  safeKeyEqual,
  createServer,
  startBackend,
};
