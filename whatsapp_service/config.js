'use strict';

const fs = require('node:fs');
const path = require('node:path');

const ROOT_DIR = path.resolve(__dirname, '..');

function parseBool(value, defaultValue = false) {
  if (value === undefined || value === null || value === '') return defaultValue;
  if (typeof value === 'boolean') return value;
  const s = String(value).trim().toLowerCase();
  if (['1', 'true', 'yes', 'on'].includes(s)) return true;
  if (['0', 'false', 'no', 'off'].includes(s)) return false;
  throw new Error(`Invalid boolean value: ${value}`);
}

function normalizeRecipient(raw) {
  if (!raw) return '';
  const str = String(raw).trim();
  if (/x/i.test(str)) return str; // preserve placeholder so validator detects it
  const digits = str.replace(/[^\d]/g, '');
  if (digits.length === 10 && /^[6-9]/.test(digits)) {
    return `91${digits}`;
  }
  if (digits.length === 11 && /^0[6-9]/.test(digits)) {
    return `91${digits.slice(1)}`;
  }
  return digits;
}

function formatInternationalPhone(raw) {
  const digits = normalizeRecipient(raw);
  if (digits && /^\d+$/.test(digits)) {
    return `+${digits}`;
  }
  return digits;
}

function validateRecipient(target) {
  if (!target || /x/i.test(target)) {
    return { valid: false, reason: 'WHATSAPP_TARGET is unset or still contains placeholder digits (e.g. 91XXXXXXXXXX)' };
  }
  if (!/^\d{8,15}$/.test(target)) {
    return { valid: false, reason: `WHATSAPP_TARGET must be 8-15 digits in international format, got ${JSON.stringify(target)}` };
  }
  return { valid: true, chatId: `${target}@c.us` };
}

function loadConfig(env = process.env) {
  const sessionDirRaw = env.WHATSAPP_SESSION_DIR || 'whatsapp_service/session';
  const sessionDir = path.isAbsolute(sessionDirRaw) ? sessionDirRaw : path.resolve(ROOT_DIR, sessionDirRaw);
  const logsDirRaw = env.LOGS_DIR || 'storage/logs';
  const logsDir = path.isAbsolute(logsDirRaw) ? logsDirRaw : path.resolve(ROOT_DIR, logsDirRaw);

  const target = normalizeRecipient(env.WHATSAPP_TARGET || env.WHATSAPP_TARGET_NUMBER || '9591152862');
  const demoTarget = normalizeRecipient(env.WHATSAPP_DEMO_TARGET || '');
  const testMode = parseBool(env.NEXGUARD_TEST_MODE, false);
  const demoAllowLive = testMode ? false : parseBool(env.WHATSAPP_DEMO_ALLOW_LIVE, false);
  const rawProd = env.WHATSAPP_PRODUCTION_DISPATCH;
  const productionDispatchExplicit = rawProd !== undefined && rawProd !== null && String(rawProd).trim() !== '';
  const productionDispatch = testMode ? false : parseBool(rawProd, true);

  return {
    host: env.WHATSAPP_IPC_HOST || env.WHATSAPP_SERVICE_HOST || '127.0.0.1',
    port: Number(env.WHATSAPP_IPC_PORT || env.WHATSAPP_SERVICE_PORT || 8001),
    apiKey: env.WHATSAPP_API_KEY || env.NEXGUARD_API_KEY || 'change-me-local-ipc-key',
    target,
    targetDisplay: formatInternationalPhone(target),
    demoTarget,
    demoAllowLive,
    sessionDir,
    logsDir,
    chromePath: env.WHATSAPP_CHROME_PATH || '/usr/bin/google-chrome',
    testMode,
    productionDispatch,
    productionDispatchExplicit,
    maxImageBytes: Number(env.WHATSAPP_MAX_IMAGE_BYTES || 5 * 1024 * 1024),
    ackTimeoutMs: Number(env.WHATSAPP_ACK_TIMEOUT_MS || 5000),
    reconnectDelayMs: Number(env.WHATSAPP_RECONNECT_DELAY_MS || 4000),
  };
}

function validateConfig(config) {
  const errors = [];
  if (!Number.isInteger(config.port) || config.port < 1 || config.port > 65535) {
    errors.push(`Invalid WHATSAPP_IPC_PORT: ${config.port}`);
  }
  if (!config.apiKey || !String(config.apiKey).trim()) {
    errors.push('WHATSAPP_API_KEY must not be empty');
  }
  if (config.productionDispatch && !config.testMode) {
    const rec = validateRecipient(config.target);
    if (!rec.valid) errors.push(rec.reason);
  }
  if (!config.testMode && config.chromePath && !fs.existsSync(config.chromePath)) {
    // Allow Puppeteer default binary if configured chromePath is absent, just record note
  }
  return errors;
}

module.exports = {
  ROOT_DIR,
  loadConfig,
  validateConfig,
  normalizeRecipient,
  formatInternationalPhone,
  validateRecipient,
};

