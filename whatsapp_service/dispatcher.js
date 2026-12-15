'use strict';

const fs = require('node:fs');
const path = require('node:path');
const { normalizeRecipient, validateRecipient, resolveSeverityRouting } = require('./config');
const { formatIncidentMessage } = require('./formatter');

const SEVERITY_PRIORITY = Object.freeze({
  CRITICAL: 1,
  HIGH: 2,
  MODERATE: 3,
  LOW: 4,
  UNKNOWN: 5,
  SUSPECTED: 6,
});

function getSeverityPriority(item) {
  const sev = String((item && (item.severity || (item.message_payload && item.message_payload.severity))) || 'UNKNOWN').toUpperCase();
  return SEVERITY_PRIORITY[sev] || 5;
}

class DispatchError extends Error {
  constructor(message, code, statusCode = 500) {
    super(message);
    this.name = 'DispatchError';
    this.code = code;
    this.statusCode = statusCode;
  }
}

class WhatsAppWebTransport {
  /**
   * Unofficial WhatsApp Web transport powered by whatsapp-web.js.
   * Replace with CloudApiTransport for official WhatsApp Business Cloud API.
   */
  constructor(sessionManager, config, wwebjs = null) {
    this.session = sessionManager;
    this.config = config;
    this.wwebjs = wwebjs;
    this._ackWaiters = new Map();
    this._attachedClient = null;
  }

  _bindAckListener() {
    const client = this.session.client;
    if (!client || client === this._attachedClient) return;
    this._attachedClient = client;
    client.on('message_ack', (msg, ack) => {
      const id = msg && msg.id ? msg.id._serialized : null;
      if (!id) return;
      const waiter = this._ackWaiters.get(id);
      if (waiter) {
        clearTimeout(waiter.timer);
        this._ackWaiters.delete(id);
        waiter.resolve(ack);
      }
    });
  }

  async sendAlert({ digits, chatId, caption, imagePath, imageBuffer, imageMime, imageName }) {
    if (!this.session.ready || !this.session.client) {
      throw new DispatchError(
        `WhatsApp session is not ready (state=${this.session.state})`,
        'WHATSAPP_NOT_READY',
        503
      );
    }

    this._bindAckListener();
    const { MessageMedia } = this.wwebjs || require('whatsapp-web.js');
    const log = this.config.logger || console;

    let resolvedChatId = chatId;
    if (digits && typeof this.session.client.getNumberId === 'function') {
      const numberId = await this.session.client.getNumberId(digits);
      if (!numberId) {
        throw new DispatchError(
          `Recipient +${digits} is not registered on WhatsApp`,
          'UNREGISTERED_RECIPIENT',
          400
        );
      }
      resolvedChatId = numberId._serialized || chatId;
    }
    log.info('[WHATSAPP] Recipient validation successful');

    let media = null;
    if (imageBuffer && imageBuffer.length > 0) {
      media = new MessageMedia(imageMime || 'image/jpeg', imageBuffer.toString('base64'), imageName || 'incident.jpg');
      log.info('[WHATSAPP] Snapshot attached');
    } else if (imagePath) {
      if (!fs.existsSync(imagePath)) {
        throw new DispatchError(
          `Evidence snapshot not found: ${imagePath}`,
          'MISSING_EVIDENCE_IMAGE',
          400
        );
      }
      media = MessageMedia.fromFilePath(imagePath);
      log.info('[WHATSAPP] Snapshot attached');
    } else if (this.config.requireEvidenceImage) {
      throw new DispatchError('Evidence snapshot is required for emergency alerts', 'MISSING_EVIDENCE_IMAGE', 400);
    }

    log.info('[WHATSAPP] Sending message');
    const sent = media
      ? await this.session.client.sendMessage(resolvedChatId, media, { caption })
      : await this.session.client.sendMessage(resolvedChatId, caption);

    const msgId = sent && sent.id ? sent.id._serialized : null;
    log.info('[WHATSAPP] Message submission successful');
    if (msgId) {
      log.info(`[WHATSAPP] Message ID: ${msgId}`);
    }
    let ackStatus = null;
    if (msgId && this.config.ackTimeoutMs > 0) {
      ackStatus = await new Promise((resolve) => {
        const timer = setTimeout(() => {
          this._ackWaiters.delete(msgId);
          resolve(null);
        }, this.config.ackTimeoutMs);
        this._ackWaiters.set(msgId, { timer, resolve });
      });
    }

    const dispatchStatus = ackStatus !== null && ackStatus >= 1
      ? 'DELIVERED'
      : msgId
        ? 'ACCEPTED'
        : 'SUBMITTED';

    return {
      provider: 'whatsapp-web.js',
      recipient_chat_id: resolvedChatId,
      message_id: msgId,
      ack: ackStatus,
      delivery_confirmed: ackStatus !== null && ackStatus >= 1,
      dispatch_status: dispatchStatus,
    };
  }
}

class CloudApiTransport {
  /**
   * Modular stub for the official Meta WhatsApp Business Cloud API.
   * Implement POST https://graph.facebook.com/v20.0/<PHONE_NUMBER_ID>/messages here.
   */
  constructor(options = {}) {
    this.options = options;
  }

  async sendAlert() {
    throw new DispatchError(
      'CloudApiTransport is a modular placeholder; configure WhatsApp Business Cloud API credentials to enable.',
      'CLOUD_API_NOT_CONFIGURED',
      501
    );
  }
}

class EmergencyDispatcher {
  constructor({ config, sessionManager, transport = null, logger = console }) {
    this.config = config;
    this.session = sessionManager;
    this.logger = logger;
    if (!config.logger) config.logger = logger;
    this.transport = transport || new WhatsAppWebTransport(sessionManager, config);

    fs.mkdirSync(config.sessionDir, { recursive: true });
    this.pendingSnapshotsDir = path.join(config.sessionDir, 'pending_snapshots');
    fs.mkdirSync(this.pendingSnapshotsDir, { recursive: true });
    fs.mkdirSync(config.logsDir, { recursive: true });
    this.ledgerPath = path.join(config.sessionDir, 'dispatch_ledger.json');
    this.pendingPath = path.join(config.sessionDir, 'pending_incidents.json');
    this.incidentRecipientsPath = path.join(config.sessionDir, 'incident_recipients.json');
    this.reviewQueuePath = path.join(config.sessionDir, 'review_incidents.json');
    this.logPath = path.join(config.logsDir, 'whatsapp_dispatch.jsonl');
    this._ledger = this._readJson(this.ledgerPath, {});
    this._pending = this._readJson(this.pendingPath, []);
    this._incidentRecipients = this._readJson(this.incidentRecipientsPath, {});
    this._reviewQueue = this._readJson(this.reviewQueuePath, []);
    this._retryTimer = null;
    this._flushing = false;
  }

  _recordIncidentRecipientMapping(
    incidentId,
    {
      severity,
      tier = null,
      recipient = null,
      recipientChatId = null,
      dispatchKey = incidentId,
      dispatchStatus,
      isEscalation = false,
      previousSeverity = null,
      messageId = null,
      error = null,
    }
  ) {
    const existing = this._incidentRecipients[incidentId] || {
      incident_id: incidentId,
      initial_severity: severity,
      current_severity: severity,
      current_recipient: recipient || null,
      recipients_notified: [],
      history: [],
    };
    existing.current_severity = severity;
    if (recipient) {
      existing.current_recipient = recipient;
    }
    const item = {
      dispatch_key: dispatchKey,
      severity,
      routing_tier: tier,
      recipient: recipient || null,
      recipient_chat_id: recipientChatId || (recipient ? `${recipient}@c.us` : null),
      dispatch_status: dispatchStatus,
      is_escalation: Boolean(isEscalation),
      previous_severity: previousSeverity || null,
      message_id: messageId || null,
      error: error || null,
      updated_at: new Date().toISOString(),
    };
    const idx = existing.history.findIndex((h) => h.dispatch_key === dispatchKey);
    if (idx >= 0) {
      existing.history[idx] = item;
    } else {
      existing.history.push(item);
    }
    const sentStatuses = new Set(['SENT', 'ACCEPTED', 'SUBMITTED', 'DELIVERED', 'SIMULATED', 'DEMO_SAFE']);
    if (recipient && sentStatuses.has(dispatchStatus) && !existing.recipients_notified.includes(recipient)) {
      existing.recipients_notified.push(recipient);
    }
    this._incidentRecipients[incidentId] = existing;
    this._writeJson(this.incidentRecipientsPath, this._incidentRecipients);
    return existing;
  }

  getIncidentRecipientMapping(incidentId) {
    return this._incidentRecipients[incidentId] || null;
  }

  _recordForReview(incident, attachment, ledgerKey, severity, reason, isEsc) {
    const id = incident.incident_id;
    const now = new Date().toISOString();
    const snapshotPath = this._persistPendingSnapshot(id, attachment) || incident.snapshot_path || null;
    const record = {
      status: 'review_required',
      dispatch_status: 'REVIEW_REQUIRED',
      incident_id: id,
      dispatch_key: ledgerKey,
      severity,
      routing_tier: 'UNKNOWN',
      is_escalation: Boolean(isEsc),
      recipient: null,
      recipient_valid: false,
      reason,
      camera_id: incident.camera_id || null,
      camera_location: incident.camera_location || null,
      confidence: incident.confidence ?? null,
      snapshot_path: snapshotPath,
      has_image: Boolean(attachment.imageBuffer || attachment.imagePath || snapshotPath),
      recorded_at: now,
    };
    if (!this._reviewQueue.some((item) => (item.dispatch_key || item.incident_id) === ledgerKey)) {
      this._reviewQueue.push(record);
      this._writeJson(this.reviewQueuePath, this._reviewQueue);
    }
    this._ledger[ledgerKey] = record;
    this._writeJson(this.ledgerPath, this._ledger);
    this._recordIncidentRecipientMapping(id, {
      severity,
      tier: 'UNKNOWN',
      recipient: null,
      dispatchKey: ledgerKey,
      dispatchStatus: 'REVIEW_REQUIRED',
      isEscalation: isEsc,
      previousSeverity: incident.previous_severity || null,
    });
    this._appendLog(record);
    this.logger.info(`[WHATSAPP] ${id} (${severity}) recorded for manual review; alert not dispatched`);
    return record;
  }

  _readJson(filePath, fallback) {
    try {
      if (fs.existsSync(filePath)) {
        return JSON.parse(fs.readFileSync(filePath, 'utf8'));
      }
    } catch (_) {
      // ignore corrupted file and recover cleanly
    }
    return fallback;
  }

  _writeJson(filePath, data) {
    const tmp = `${filePath}.tmp`;
    fs.writeFileSync(tmp, JSON.stringify(data, null, 2), 'utf8');
    fs.renameSync(tmp, filePath);
  }

  _appendLog(entry) {
    const line = JSON.stringify({ logged_at: new Date().toISOString(), ...entry });
    fs.appendFileSync(this.logPath, `${line}\n`, 'utf8');
  }

  _persistPendingSnapshot(incidentId, attachment = {}) {
    if (attachment.imagePath && fs.existsSync(attachment.imagePath)) {
      return attachment.imagePath;
    }
    if (attachment.imageBuffer && attachment.imageBuffer.length > 0) {
      const targetPath = path.join(this.pendingSnapshotsDir, `${incidentId}.jpg`);
      if (!fs.existsSync(targetPath)) {
        fs.writeFileSync(targetPath, attachment.imageBuffer);
      }
      return targetPath;
    }
    return attachment.imagePath || null;
  }

  _retainPending(incident, attachment, messageText, recipientTarget, reason, status = 'QUEUED') {
    const now = new Date().toISOString();
    const id = incident.incident_id;
    const isEsc = incident.is_escalation === true || incident.is_escalation === 'true';
    const sev = String(incident.severity || 'UNKNOWN').toUpperCase();
    const dispatchKey = incident.dispatch_key || (isEsc ? `${id}:ESCALATION:${sev}` : id);
    const existing = this._pending.find((p) => (p.dispatch_key || p.incident_id) === dispatchKey);
    const snapshotPath = this._persistPendingSnapshot(id, attachment) || (existing && existing.snapshot_path) || null;
    const maxAttempts = Number(this.config.maxRetryAttempts || 8);

    if (!existing) {
      const attempts = 1;
      const backoffMs = Math.min(60000, 2000 * (2 ** Math.max(0, attempts - 1)));
      this._pending.push({
        incident_id: id,
        dispatch_key: dispatchKey,
        severity: sev,
        priority: getSeverityPriority({ severity: sev }),
        recipient: recipientTarget,
        message_payload: { ...incident, formatted_message: messageText },
        snapshot_path: snapshotPath,
        dispatch_status: status,
        attempt_count: attempts,
        created_at: now,
        last_attempt_at: now,
        next_retry_at: new Date(Date.now() + backoffMs).toISOString(),
        message_id: null,
        last_error: reason,
      });
    } else {
      existing.attempt_count = Number(existing.attempt_count || 0) + 1;
      existing.last_attempt_at = now;
      existing.last_error = reason;
      existing.severity = sev;
      existing.priority = getSeverityPriority({ severity: sev });
      if (snapshotPath && !existing.snapshot_path) {
        existing.snapshot_path = snapshotPath;
      }
      if (existing.attempt_count >= maxAttempts) {
        existing.dispatch_status = 'FAILED';
      } else {
        existing.dispatch_status = status;
        const backoffMs = Math.min(60000, 2000 * (2 ** Math.max(0, existing.attempt_count - 1)));
        existing.next_retry_at = new Date(Date.now() + backoffMs).toISOString();
      }
    }
    this._writeJson(this.pendingPath, this._pending);
    this.logger.info('[WHATSAPP] Incident retained in retry queue');
  }

  reviewCount() {
    return this._reviewQueue.length;
  }

  pendingCount() {
    return this._pending.filter((p) => p.dispatch_status !== 'FAILED').length;
  }

  failedCount() {
    return this._pending.filter((p) => p.dispatch_status === 'FAILED').length;
  }

  startQueueWorker(intervalMs = 5000) {
    if (this._retryTimer) return;
    this._retryTimer = setInterval(() => {
      this.flushPending(false).catch(() => {});
    }, Math.max(1000, intervalMs));
    if (typeof this._retryTimer.unref === 'function') {
      this._retryTimer.unref();
    }
  }

  stopQueueWorker() {
    if (this._retryTimer) {
      clearInterval(this._retryTimer);
      this._retryTimer = null;
    }
  }

  async flushPending(force = false) {
    if (this._flushing) return { flushed: 0, remaining: this.pendingCount() };
    if (!this.config.testMode && (!this.session.ready || this.session.state !== 'READY')) {
      return { flushed: 0, remaining: this.pendingCount() };
    }
    this._flushing = true;
    let flushed = 0;
    try {
      const nowMs = Date.now();
      const snapshotList = [...this._pending].sort((a, b) => {
        const pa = getSeverityPriority(a);
        const pb = getSeverityPriority(b);
        if (pa !== pb) return pa - pb;
        return String(a.created_at || '').localeCompare(String(b.created_at || ''));
      });
      for (const item of snapshotList) {
        if (item.dispatch_status === 'FAILED') continue;
        if (!force && item.next_retry_at && Date.parse(item.next_retry_at) > nowMs) continue;
        try {
          const payload = item.message_payload || {
            incident_id: item.incident_id,
            camera_id: item.camera_id,
            camera_location: item.camera_location,
            confidence: item.confidence,
            involved_track_ids: item.involved_track_ids,
            damage_assessment: item.damage_assessment,
            timestamp: item.timestamp,
          };
          const snap = item.snapshot_path || (payload && payload.snapshot_path) || null;
          const attach = snap ? { imagePath: snap } : {};
          await this.dispatch(payload, attach);
          flushed += 1;
        } catch (err) {
          this.logger.error(`[WHATSAPP ERROR] Pending flush error for ${item.incident_id}: ${err.message}`);
          const itemKey = item.dispatch_key || item.incident_id;
          const entry = this._pending.find((p) => (p.dispatch_key || p.incident_id) === itemKey);
          if (entry && (!entry.next_retry_at || entry.last_error !== err.message)) {
            this._retainPending(
              item.message_payload || item,
              {},
              '',
              item.recipient || this.config.target,
              err.message,
              err.code === 'INVALID_PAYLOAD' ? 'FAILED' : 'QUEUED'
            );
          }
        }
      }
      return { flushed, remaining: this.pendingCount() };
    } finally {
      this._flushing = false;
    }
  }

  async dispatch(incident, attachment = {}) {
    const id = incident && incident.incident_id;
    if (!id) {
      throw new DispatchError('Missing incident_id', 'INVALID_PAYLOAD', 400);
    }
    const isEsc = incident.is_escalation === true || incident.is_escalation === 'true';
    const hasSeverityField = incident.severity !== undefined
      && incident.severity !== null
      && String(incident.severity).trim() !== '';
    const sev = hasSeverityField ? String(incident.severity).trim().toUpperCase() : 'UNKNOWN';
    const ledgerKey = incident.dispatch_key || (isEsc ? `${id}:ESCALATION:${sev}` : id);

    if (this._ledger[ledgerKey] && this._ledger[ledgerKey].dispatch_status !== 'FAILED') {
      return {
        ...this._ledger[ledgerKey],
        status: 'duplicate',
        original_status: this._ledger[ledgerKey].status,
        cached: true,
      };
    }

    this.logger.info(`[WHATSAPP] Incident received: ${id} (severity=${sev}${isEsc ? ', escalation' : ''})`);
    const isDemo = incident.is_demo_scenario === true || incident.is_demo_scenario === 'true';
    const hasTierTargets = Boolean(this.config && (this.config.lowTarget || this.config.moderateTarget || this.config.highTarget));
    const useLegacyUnspecified = !hasSeverityField && !hasTierTargets;

    let routing;
    if (useLegacyUnspecified) {
      const legacyTarget = normalizeRecipient(
        isDemo && this.config.demoTarget ? this.config.demoTarget : (incident.target || this.config.target)
      );
      routing = {
        routable: true,
        tier: 'LEGACY',
        severity: 'LEGACY_UNSPECIFIED',
        target: legacyTarget,
        targetDisplay: legacyTarget ? `+${legacyTarget}` : '',
        fieldName: 'WHATSAPP_TARGET',
        validation: validateRecipient(legacyTarget, 'WHATSAPP_TARGET'),
      };
    } else {
      routing = resolveSeverityRouting(sev, this.config, {
        isDemo,
        demoTarget: this.config.demoTarget,
        explicitTarget: incident.target,
      });
    }

    if (!routing.routable) {
      return this._recordForReview(incident, attachment, ledgerKey, sev, routing.reason, isEsc);
    }

    const messageText = formatIncidentMessage(incident);
    const targetOverride = routing.target;
    const recipient = routing.validation;
    if (!targetOverride || /[,;\s]/.test(String(targetOverride))) {
      throw new DispatchError(`Invalid single-recipient routing target for ${id}`, 'INVALID_RECIPIENT', 400);
    }

    if (isDemo && !this.config.demoAllowLive && !this.config.demoTarget) {
      const reason = 'Judge demo safe dispatcher (WHATSAPP_DEMO_ALLOW_LIVE=false)';
      const record = {
        status: 'simulated',
        dispatch_status: 'DEMO_SAFE',
        incident_id: id,
        dispatch_key: ledgerKey,
        severity: sev,
        routing_tier: routing.tier,
        recipient: targetOverride || null,
        recipient_display: routing.targetDisplay || null,
        routing_env_key: routing.fieldName,
        is_demo_scenario: true,
        scenario_id: incident.scenario_id || null,
        reason,
        recipient_valid: recipient.valid,
        has_image: Boolean(attachment.imageBuffer || attachment.imagePath),
        timestamp: new Date().toISOString(),
      };
      this._ledger[ledgerKey] = record;
      this._writeJson(this.ledgerPath, this._ledger);
      this._recordIncidentRecipientMapping(id, {
        severity: sev,
        tier: routing.tier,
        recipient: targetOverride || null,
        dispatchKey: ledgerKey,
        dispatchStatus: 'DEMO_SAFE',
        isEscalation: isEsc,
        previousSeverity: incident.previous_severity || null,
      });
      this._appendLog({ ...record, message_preview: messageText.slice(0, 140) });
      this.logger.info(`[WHATSAPP DEMO] Demo alert handled safely for ${id} (${reason})`);
      return record;
    }

    if (this.config.testMode || !this.config.productionDispatch) {
      const reason = this.config.testMode
        ? 'NEXGUARD_TEST_MODE=true (safe simulation)'
        : 'WHATSAPP_PRODUCTION_DISPATCH=false (safe simulation)';
      const record = {
        status: 'simulated',
        dispatch_status: 'SIMULATED',
        incident_id: id,
        dispatch_key: ledgerKey,
        severity: sev,
        routing_tier: routing.tier,
        routing_env_key: routing.fieldName,
        recipient: targetOverride || null,
        recipient_display: routing.targetDisplay || null,
        is_escalation: isEsc,
        previous_severity: incident.previous_severity || null,
        reason,
        recipient_valid: recipient.valid,
        has_image: Boolean(attachment.imageBuffer || attachment.imagePath),
        timestamp: new Date().toISOString(),
      };
      this._ledger[ledgerKey] = record;
      this._writeJson(this.ledgerPath, this._ledger);
      this._recordIncidentRecipientMapping(id, {
        severity: sev,
        tier: routing.tier,
        recipient: targetOverride || null,
        dispatchKey: ledgerKey,
        dispatchStatus: 'SIMULATED',
        isEscalation: isEsc,
        previousSeverity: incident.previous_severity || null,
      });
      this._appendLog({ ...record, message_preview: messageText.slice(0, 120) });
      this.logger.info(`[WHATSAPP] Simulated dispatch for ${id} -> ${routing.targetDisplay || targetOverride} (${reason})`);
      return record;
    }

    if (!recipient.valid) {
      this._retainPending(incident, attachment, messageText, targetOverride, recipient.reason, 'FAILED');
      this._recordIncidentRecipientMapping(id, {
        severity: sev,
        tier: routing.tier,
        recipient: targetOverride || null,
        dispatchKey: ledgerKey,
        dispatchStatus: 'FAILED',
        isEscalation: isEsc,
        previousSeverity: incident.previous_severity || null,
        error: recipient.reason,
      });
      this._appendLog({
        status: 'failed',
        dispatch_status: 'FAILED',
        incident_id: id,
        dispatch_key: ledgerKey,
        severity: sev,
        routing_tier: routing.tier,
        recipient: targetOverride || null,
        code: 'INVALID_RECIPIENT',
        error: recipient.reason,
      });
      this.logger.error(`[WHATSAPP ERROR] ${recipient.reason}`);
      throw new DispatchError(recipient.reason, 'INVALID_RECIPIENT', 400);
    }

    if (!this.session.ready || this.session.state !== 'READY') {
      const reason = `WhatsApp is disconnected (state=${this.session.state})`;
      this._retainPending(incident, attachment, messageText, targetOverride, reason, 'QUEUED');
      this._recordIncidentRecipientMapping(id, {
        severity: sev,
        tier: routing.tier,
        recipient: targetOverride,
        recipientChatId: recipient.chatId,
        dispatchKey: ledgerKey,
        dispatchStatus: 'QUEUED',
        isEscalation: isEsc,
        previousSeverity: incident.previous_severity || null,
        error: reason,
      });
      this._appendLog({
        status: 'failed',
        dispatch_status: 'QUEUED',
        incident_id: id,
        dispatch_key: ledgerKey,
        severity: sev,
        routing_tier: routing.tier,
        recipient: targetOverride,
        code: 'WHATSAPP_DISCONNECTED',
        error: reason,
      });
      this.logger.error(`[WHATSAPP ERROR] ${reason}`);
      throw new DispatchError(reason, 'WHATSAPP_DISCONNECTED', 503);
    }

    try {
      const result = await this.transport.sendAlert({
        digits: targetOverride,
        chatId: recipient.chatId,
        caption: messageText,
        imagePath: attachment.imagePath,
        imageBuffer: attachment.imageBuffer,
        imageMime: attachment.imageMime,
        imageName: attachment.imageName,
      });

      const record = {
        status: 'sent',
        dispatch_status: result.dispatch_status || 'ACCEPTED',
        incident_id: id,
        dispatch_key: ledgerKey,
        severity: sev,
        routing_tier: routing.tier,
        routing_env_key: routing.fieldName,
        is_escalation: isEsc,
        previous_severity: incident.previous_severity || null,
        recipient: targetOverride,
        recipient_display: routing.targetDisplay,
        recipient_chat_id: result.recipient_chat_id || recipient.chatId,
        provider: result.provider,
        message_id: result.message_id,
        ack: result.ack,
        delivery_confirmed: Boolean(result.delivery_confirmed),
        has_image: Boolean(attachment.imageBuffer || attachment.imagePath),
        sent_at: new Date().toISOString(),
      };
      this._ledger[ledgerKey] = record;
      this._writeJson(this.ledgerPath, this._ledger);
      this._pending = this._pending.filter((p) => (p.dispatch_key || p.incident_id) !== ledgerKey);
      this._writeJson(this.pendingPath, this._pending);
      this._recordIncidentRecipientMapping(id, {
        severity: sev,
        tier: routing.tier,
        recipient: targetOverride,
        recipientChatId: record.recipient_chat_id,
        dispatchKey: ledgerKey,
        dispatchStatus: record.dispatch_status,
        isEscalation: isEsc,
        previousSeverity: incident.previous_severity || null,
        messageId: result.message_id,
      });
      this._appendLog(record);
      this.logger.info(
        `[WHATSAPP] Incident=${id} final_severity=${sev} selected_recipient=${routing.targetDisplay} dispatch_status=${record.dispatch_status} msg_id=${result.message_id}`
      );
      return record;
    } catch (err) {
      const permanent = err.code === 'UNREGISTERED_RECIPIENT' || err.code === 'MISSING_EVIDENCE_IMAGE';
      const nextStatus = permanent ? 'FAILED' : 'QUEUED';
      this._retainPending(incident, attachment, messageText, targetOverride, err.message, nextStatus);
      this._recordIncidentRecipientMapping(id, {
        severity: sev,
        tier: routing.tier,
        recipient: targetOverride,
        recipientChatId: recipient.chatId,
        dispatchKey: ledgerKey,
        dispatchStatus: nextStatus,
        isEscalation: isEsc,
        previousSeverity: incident.previous_severity || null,
        error: err.message,
      });
      this._appendLog({
        status: 'failed',
        dispatch_status: nextStatus,
        incident_id: id,
        dispatch_key: ledgerKey,
        severity: sev,
        routing_tier: routing.tier,
        recipient: targetOverride,
        code: err.code || 'DISPATCH_ERROR',
        error: err.message,
      });
      this.logger.error(`[WHATSAPP ERROR] ${err.message}`);
      if (err instanceof DispatchError) throw err;
      throw new DispatchError(err.message, 'DISPATCH_ERROR', 502);
    }
  }
}

module.exports = {
  DispatchError,
  WhatsAppWebTransport,
  CloudApiTransport,
  EmergencyDispatcher,
};
