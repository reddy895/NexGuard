'use strict';

const fs = require('node:fs');
const path = require('node:path');
const { normalizeRecipient, validateRecipient } = require('./config');
const { formatIncidentMessage } = require('./formatter');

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

    let media = null;
    if (imageBuffer && imageBuffer.length > 0) {
      media = new MessageMedia(imageMime || 'image/jpeg', imageBuffer.toString('base64'), imageName || 'incident.jpg');
    } else if (imagePath && fs.existsSync(imagePath)) {
      media = MessageMedia.fromFilePath(imagePath);
    }

    const sent = media
      ? await this.session.client.sendMessage(resolvedChatId, media, { caption })
      : await this.session.client.sendMessage(resolvedChatId, caption);

    const msgId = sent && sent.id ? sent.id._serialized : null;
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

    return {
      provider: 'whatsapp-web.js',
      recipient_chat_id: resolvedChatId,
      message_id: msgId,
      ack: ackStatus,
      delivery_confirmed: ackStatus !== null && ackStatus >= 1,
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
    this.transport = transport || new WhatsAppWebTransport(sessionManager, config);
    this.logger = logger;

    fs.mkdirSync(config.sessionDir, { recursive: true });
    fs.mkdirSync(config.logsDir, { recursive: true });
    this.ledgerPath = path.join(config.sessionDir, 'dispatch_ledger.json');
    this.pendingPath = path.join(config.sessionDir, 'pending_incidents.json');
    this.logPath = path.join(config.logsDir, 'whatsapp_dispatch.jsonl');
    this._ledger = this._readJson(this.ledgerPath, {});
    this._pending = this._readJson(this.pendingPath, []);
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

  _retainPending(incident, reason) {
    const existing = this._pending.find((p) => p.incident_id === incident.incident_id);
    if (!existing) {
      this._pending.push({
        incident_id: incident.incident_id,
        camera_id: incident.camera_id,
        camera_location: incident.camera_location,
        confidence: incident.confidence,
        timestamp: incident.timestamp,
        reason,
        retained_at: new Date().toISOString(),
      });
      this._writeJson(this.pendingPath, this._pending);
    }
  }

  pendingCount() {
    return this._pending.length;
  }

  async dispatch(incident, attachment = {}) {
    const id = incident && incident.incident_id;
    if (!id) {
      throw new DispatchError('Missing incident_id', 'INVALID_PAYLOAD', 400);
    }

    if (this._ledger[id]) {
      return {
        ...this._ledger[id],
        status: 'duplicate',
        original_status: this._ledger[id].status,
        cached: true,
      };
    }

    const messageText = formatIncidentMessage(incident);
    const targetOverride = normalizeRecipient(incident.target || this.config.target);
    const recipient = validateRecipient(targetOverride);

    if (this.config.testMode || !this.config.productionDispatch) {
      const reason = this.config.testMode
        ? 'NEXGUARD_TEST_MODE=true (safe simulation)'
        : 'WHATSAPP_PRODUCTION_DISPATCH=false (safe simulation)';
      const record = {
        status: 'simulated',
        incident_id: id,
        reason,
        recipient_valid: recipient.valid,
        has_image: Boolean(attachment.imageBuffer || attachment.imagePath),
        timestamp: new Date().toISOString(),
      };
      this._ledger[id] = record;
      this._writeJson(this.ledgerPath, this._ledger);
      this._appendLog({ ...record, message_preview: messageText.slice(0, 120) });
      this.logger.info(`[whatsapp] Simulated dispatch for ${id} (${reason})`);
      return record;
    }

    if (!recipient.valid) {
      this._retainPending(incident, recipient.reason);
      this._appendLog({ status: 'failed', incident_id: id, code: 'INVALID_RECIPIENT', error: recipient.reason });
      throw new DispatchError(recipient.reason, 'INVALID_RECIPIENT', 400);
    }

    if (!this.session.ready) {
      const reason = `WhatsApp is disconnected (state=${this.session.state})`;
      this._retainPending(incident, reason);
      this._appendLog({ status: 'failed', incident_id: id, code: 'WHATSAPP_DISCONNECTED', error: reason });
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
        incident_id: id,
        recipient: targetOverride,
        recipient_chat_id: result.recipient_chat_id || recipient.chatId,
        provider: result.provider,
        message_id: result.message_id,
        ack: result.ack,
        delivery_confirmed: Boolean(result.delivery_confirmed),
        has_image: Boolean(attachment.imageBuffer || attachment.imagePath),
        sent_at: new Date().toISOString(),
      };
      this._ledger[id] = record;
      this._writeJson(this.ledgerPath, this._ledger);
      this._pending = this._pending.filter((p) => p.incident_id !== id);
      this._writeJson(this.pendingPath, this._pending);
      this._appendLog(record);
      this.logger.info(`[whatsapp] Emergency alert SENT for ${id} (msg_id=${result.message_id})`);
      return record;
    } catch (err) {
      this._retainPending(incident, err.message);
      this._appendLog({
        status: 'failed',
        incident_id: id,
        code: err.code || 'DISPATCH_ERROR',
        error: err.message,
      });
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
