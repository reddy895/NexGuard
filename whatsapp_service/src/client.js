'use strict';

const fs = require('node:fs');
const { EventEmitter } = require('node:events');
const { formatIncident } = require('./formatter');

class WhatsAppError extends Error {
  constructor(message, code, statusCode) {
    super(message);
    this.name = 'WhatsAppError';
    this.code = code;
    this.statusCode = statusCode || 500;
  }
}

class WhatsAppClient extends EventEmitter {
  constructor(config, logger = console) {
    super();
    this.config = config;
    this.logger = logger;
    this.client = null;
    this.ready = false;
    this.state = 'idle';
    this.lastQr = null;
    this._ackWaiters = new Map();
  }

  async start() {
    if (this.config.dryRun) {
      this.state = 'dry_run';
      this.ready = true;
      this.logger.info('[whatsapp] dry-run mode: no WhatsApp Web session is opened');
      return;
    }
    this._create();
    this.state = 'starting';
    this.logger.info('[whatsapp] initializing WhatsApp Web; scan the QR code when it appears');
    this.client.initialize().catch((error) => {
      this.state = 'error';
      this.ready = false;
      this.logger.error(`[whatsapp] initialization failed: ${error.message}`);
      this.emit('error', error);
    });
  }

  _create() {
    /* eslint-disable global-require */
    const { Client, LocalAuth } = require('whatsapp-web.js');
    const qrcode = require('qrcode-terminal');
    /* eslint-enable global-require */

    const puppeteer = {
      headless: true,
      args: ['--no-sandbox', '--disable-setuid-sandbox', '--disable-dev-shm-usage', '--disable-gpu'],
    };
    if (this.config.chromePath && fs.existsSync(this.config.chromePath)) {
      puppeteer.executablePath = this.config.chromePath;
    }

    this.client = new Client({
      authStrategy: new LocalAuth({ dataPath: this.config.sessionDir }),
      puppeteer,
      qrMaxRetries: 5,
      takeoverOnConflict: true,
    });

    this.client.on('qr', (qr) => {
      this.lastQr = qr;
      this.state = 'qr';
      this.ready = false;
      this.logger.info('[whatsapp] scan this QR code with the target phone');
      qrcode.generate(qr, { small: true });
    });
    this.client.on('authenticated', () => {
      this.state = 'authenticated';
      this.lastQr = null;
      this.logger.info('[whatsapp] authenticated');
    });
    this.client.on('ready', () => {
      this.state = 'ready';
      this.ready = true;
      this.logger.info('[whatsapp] ready to send messages');
    });
    this.client.on('disconnected', (reason) => {
      this.state = 'disconnected';
      this.ready = false;
      this.logger.warn(`[whatsapp] disconnected: ${reason}`);
    });
    this.client.on('auth_failure', (message) => {
      this.state = 'auth_failure';
      this.ready = false;
      this.logger.error(`[whatsapp] authentication failed: ${message}`);
    });
    this.client.on('message_ack', (message, ack) => {
      const id = message && message.id ? message.id._serialized : null;
      const waiter = id ? this._ackWaiters.get(id) : null;
      if (waiter) {
        clearTimeout(waiter.timer);
        this._ackWaiters.delete(id);
        waiter.resolve(ack);
      }
      this.emit('ack', { id, ack });
    });
  }

  getStatus() {
    return {
      ready: this.ready,
      state: this.state,
      dry_run: this.config.dryRun,
      target_configured: Boolean(this.config.target),
      qr_pending: Boolean(this.lastQr),
    };
  }

  async sendIncident(payload, snapshotPath) {
    if (this.config.dryRun) {
      return {
        ok: true,
        status: 'dry_run',
        dry_run: true,
        message_id: null,
        ack: 0,
        delivered: false,
      };
    }
    if (!this.ready || !this.client) {
      throw new WhatsAppError('WhatsApp client is not ready', 'NOT_READY', 503);
    }
    if (!this.config.target) {
      throw new WhatsAppError('WHATSAPP_TARGET_NUMBER is not configured', 'NO_TARGET', 503);
    }

    let numberId;
    try {
      numberId = await this.client.getNumberId(this.config.target);
    } catch (error) {
      throw new WhatsAppError(`cannot resolve target number: ${error.message}`, 'TARGET_LOOKUP_FAILED', 502);
    }
    if (!numberId) {
      throw new WhatsAppError('target number is not registered on WhatsApp', 'TARGET_NOT_FOUND', 422);
    }

    const caption = formatIncident(payload);
    let message;
    try {
      if (snapshotPath && fs.existsSync(snapshotPath)) {
        const { MessageMedia } = require('whatsapp-web.js');
        const media = MessageMedia.fromFilePath(snapshotPath);
        message = await this.client.sendMessage(numberId._serialized, media, { caption });
      } else {
        message = await this.client.sendMessage(numberId._serialized, caption);
      }
    } catch (error) {
      throw new WhatsAppError(`send failed: ${error.message}`, 'SEND_FAILED', 502);
    }

    const messageId = message && message.id ? message.id._serialized || message.id.id : null;
    let ack = Number.isInteger(message && message.ack) ? message.ack : 0;
    if (ack < 2 && messageId) {
      ack = await this._waitForAck(messageId, this.config.ackTimeoutMs, ack);
    }
    return {
      ok: true,
      status: ack >= 2 ? 'delivered' : 'accepted',
      dry_run: false,
      message_id: messageId,
      ack,
      delivered: ack >= 2,
    };
  }

  _waitForAck(messageId, timeoutMs, initialAck) {
    if (!timeoutMs) return Promise.resolve(initialAck);
    return new Promise((resolve) => {
      const timer = setTimeout(() => {
        this._ackWaiters.delete(messageId);
        resolve(initialAck);
      }, timeoutMs);
      timer.unref?.();
      this._ackWaiters.set(messageId, {
        timer,
        resolve: (ack) => resolve(Math.max(ack, initialAck)),
      });
    });
  }

  async stop() {
    this.ready = false;
    for (const waiter of this._ackWaiters.values()) {
      clearTimeout(waiter.timer);
      waiter.resolve(0);
    }
    this._ackWaiters.clear();
    if (this.client) {
      try {
        await this.client.destroy();
      } catch (error) {
        this.logger.warn(`[whatsapp] shutdown warning: ${error.message}`);
      }
      this.client = null;
    }
    this.state = 'stopped';
  }
}

module.exports = { WhatsAppClient, WhatsAppError };
