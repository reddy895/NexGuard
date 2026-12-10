'use strict';

const fs = require('node:fs');
const { EventEmitter } = require('node:events');

const WA_STATE = Object.freeze({
  INITIALIZING: 'INITIALIZING',
  QR_REQUIRED: 'QR_REQUIRED',
  AUTHENTICATED: 'AUTHENTICATED',
  READY: 'READY',
  DISCONNECTED: 'DISCONNECTED',
  AUTH_FAILURE: 'AUTH_FAILURE',
  ERROR: 'ERROR',
  TEST_MODE: 'TEST_MODE',
});

class WhatsAppSessionManager extends EventEmitter {
  constructor(config, deps = {}) {
    super();
    this.config = config;
    this.output = deps.output || console;
    this.qrGenerator = deps.qrGenerator || null;
    this.wwebjs = deps.wwebjs || null;

    this.client = null;
    this.state = WA_STATE.DISCONNECTED;
    this.ready = false;
    this.authenticated = false;
    this.lastQr = null;
    this.lastError = null;
    this.lastReadyAt = null;
    this._stopping = false;
    this._reconnectTimer = null;
    this._readyWatchdog = null;
  }

  _clearReadyWatchdog() {
    if (this._readyWatchdog) {
      clearTimeout(this._readyWatchdog);
      this._readyWatchdog = null;
    }
  }

  _armReadyWatchdog() {
    this._clearReadyWatchdog();
    const timeoutMs = Number(
      this.config.readyTimeoutMs !== undefined
        ? this.config.readyTimeoutMs
        : process.env.WHATSAPP_READY_TIMEOUT_MS || 35000
    );
    if (!Number.isFinite(timeoutMs) || timeoutMs <= 0 || this.config.testMode) {
      return;
    }
    this._readyWatchdog = setTimeout(() => {
      this._readyWatchdog = null;
      if (this._stopping || this.ready || this.state !== WA_STATE.AUTHENTICATED) {
        return;
      }
      const msg = `Client stuck in AUTHENTICATED state after ${timeoutMs}ms without READY; restarting client with saved session`;
      this.lastError = msg;
      this.state = WA_STATE.DISCONNECTED;
      this.output.error(`[WHATSAPP ERROR] ${msg}`);
      this.emit('disconnected', msg);
      this._scheduleReconnect(
        this.config.reconnectDelayMs ? Math.min(1000, this.config.reconnectDelayMs) : 1000
      );
    }, timeoutMs);
  }

  _printBanner() {
    this.output.log('NEXGUARD WHATSAPP SERVICE');
    this.output.log('-------------------------');
    const modeLabel = this.config.testMode
      ? 'TEST SIMULATION (NEXGUARD_TEST_MODE=true)'
      : this.config.productionDispatch
        ? `PRODUCTION LIVE DISPATCH -> ${this.config.targetDisplay || this.config.target}`
        : 'SAFE SIMULATION (WHATSAPP_PRODUCTION_DISPATCH=false)';
    this.output.log(`Mode: ${modeLabel}`);
    this.output.log('Initializing WhatsApp...\n');
  }

  async start() {
    this._stopping = false;
    this._printBanner();

    if (this.config.testMode) {
      this.state = WA_STATE.TEST_MODE;
      this.ready = true;
      this.authenticated = true;
      this.lastReadyAt = new Date().toISOString();
      this.output.log('Safe test mode active (browser session disabled).');
      this.output.log('Emergency dispatcher initialized.');
      this.output.log('Listening for incident events...');
      return;
    }

    fs.mkdirSync(this.config.sessionDir, { recursive: true });
    this._createClient();
    this.state = WA_STATE.INITIALIZING;
    this.output.log('[WHATSAPP] Client initializing');
    this.output.log('Waiting for QR authentication...\n');

    this.client.initialize().catch((err) => {
      this._clearReadyWatchdog();
      this.state = WA_STATE.ERROR;
      this.ready = false;
      this.lastError = err.message;
      this.output.error(`[WHATSAPP ERROR] Initialization error: ${err.message}`);
      this.emit('error', err);
    });
  }

  _createClient() {
    const { Client, LocalAuth } = this.wwebjs || require('whatsapp-web.js');
    const qrcode = this.qrGenerator || require('qrcode-terminal');

    const puppeteer = {
      headless: true,
      args: [
        '--no-sandbox',
        '--disable-setuid-sandbox',
        '--disable-dev-shm-usage',
        '--disable-gpu',
      ],
    };
    if (this.config.chromePath && fs.existsSync(this.config.chromePath)) {
      puppeteer.executablePath = this.config.chromePath;
    }

    this.client = new Client({
      authStrategy: new LocalAuth({ dataPath: this.config.sessionDir }),
      puppeteer,
      qrMaxRetries: 8,
      takeoverOnConflict: true,
    });

    this.client.on('qr', (qr) => {
      this._clearReadyWatchdog();
      this.lastQr = qr;
      this.state = WA_STATE.QR_REQUIRED;
      this.ready = false;
      this.authenticated = false;
      this.output.log('[WHATSAPP] QR authentication required');
      qrcode.generate(qr, { small: true });
      this.output.log('\nScan using WhatsApp Linked Devices.\n');
      this.emit('qr', qr);
    });

    this.client.on('authenticated', () => {
      this.lastQr = null;
      this.authenticated = true;
      this.ready = false; // Only READY allows dispatch
      this.state = WA_STATE.AUTHENTICATED;
      this.output.log('[WHATSAPP] Authentication successful');
      this.output.log('Authentication successful!\n');
      this.output.log('Session saved. Syncing WhatsApp Web...');
      this._armReadyWatchdog();
      this.emit('authenticated');
    });

    this.client.on('loading_screen', (percent, message) => {
      this.output.log(`[WHATSAPP] Syncing session: ${percent}% (${message || 'loading'})`);
    });

    this.client.on('change_state', (waState) => {
      this.output.log(`[WHATSAPP] Client state changed: ${waState}`);
    });

    this.client.on('ready', () => {
      this._clearReadyWatchdog();
      this.ready = true;
      this.authenticated = true;
      this.state = WA_STATE.READY;
      this.lastError = null;
      this.lastReadyAt = new Date().toISOString();
      this.output.log('[WHATSAPP] Client READY');
      this.output.log('Emergency dispatcher initialized.');
      this.output.log('Listening for incident events...');
      this.emit('ready');
    });

    this.client.on('disconnected', (reason) => {
      this._clearReadyWatchdog();
      this.ready = false;
      this.state = WA_STATE.DISCONNECTED;
      this.lastError = String(reason || 'disconnected');
      this.output.warn(`[WHATSAPP ERROR] Disconnected: ${this.lastError}`);
      this.emit('disconnected', this.lastError);
      if (!this._stopping) {
        this._scheduleReconnect();
      }
    });

    this.client.on('auth_failure', (msg) => {
      this._clearReadyWatchdog();
      this.ready = false;
      this.authenticated = false;
      this.state = WA_STATE.AUTH_FAILURE;
      this.lastError = `Authentication failed: ${msg}`;
      this.output.error(`[WHATSAPP ERROR] ${this.lastError}`);
      this.emit('auth_failure', this.lastError);
    });
  }

  _scheduleReconnect(overrideDelayMs = null) {
    if (this._reconnectTimer || this._stopping) return;
    const delay = overrideDelayMs !== null
      ? Math.max(20, overrideDelayMs)
      : Math.max(100, this.config.reconnectDelayMs || 4000);
    this._reconnectTimer = setTimeout(async () => {
      this._reconnectTimer = null;
      if (this._stopping) return;
      this.output.log('[WHATSAPP] Attempting session reconnection...');
      try {
        if (this.client) {
          await this.client.destroy().catch(() => {});
        }
        this._createClient();
        this.state = WA_STATE.INITIALIZING;
        await this.client.initialize();
      } catch (err) {
        this.state = WA_STATE.ERROR;
        this.lastError = err.message;
        this.output.error(`[WHATSAPP ERROR] Reconnect failed: ${err.message}`);
      }
    }, delay);
  }

  async stop() {
    this._stopping = true;
    this._clearReadyWatchdog();
    if (this._reconnectTimer) {
      clearTimeout(this._reconnectTimer);
      this._reconnectTimer = null;
    }
    this.ready = false;
    if (this.client) {
      try {
        await this.client.destroy();
      } catch (_) {
        // ignore cleanup error on shutdown
      }
      this.client = null;
    }
    this.state = WA_STATE.DISCONNECTED;
  }
}

module.exports = { WA_STATE, WhatsAppSessionManager };
