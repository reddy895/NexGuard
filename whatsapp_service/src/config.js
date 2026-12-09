'use strict';

const path = require('node:path');

const ROOT = path.resolve(__dirname, '..', '..');

function bool(value, fallback) {
  if (value === undefined || value === null || String(value).trim() === '') return fallback;
  const normalized = String(value).trim().toLowerCase();
  if (['1', 'true', 'yes', 'on'].includes(normalized)) return true;
  if (['0', 'false', 'no', 'off'].includes(normalized)) return false;
  throw new Error(`invalid boolean value: ${value}`);
}

function integer(value, fallback) {
  if (value === undefined || value === null || String(value).trim() === '') return fallback;
  const parsed = Number.parseInt(String(value), 10);
  if (!Number.isFinite(parsed)) throw new Error(`invalid integer value: ${value}`);
  return parsed;
}

function normalizeTarget(value) {
  const digits = String(value || '').replace(/[^0-9]/g, '');
  return digits;
}

function loadConfig(env = process.env) {
  const dryRun = bool(env.WHATSAPP_DRY_RUN, true);
  const config = {
    port: integer(env.WHATSAPP_SERVICE_PORT || env.WHATSAPP_PORT, 8001),
    host: env.WHATSAPP_SERVICE_HOST || '127.0.0.1',
    apiKey: env.WHATSAPP_API_KEY || env.NEXGUARD_API_KEY || '',
    dryRun,
    target: normalizeTarget(env.WHATSAPP_TARGET_NUMBER || env.WHATSAPP_TARGET || ''),
    sessionDir: path.resolve(ROOT, env.WHATSAPP_SESSION_DIR || 'whatsapp_service/session'),
    chromePath: env.WHATSAPP_CHROME_PATH || '/usr/bin/google-chrome',
    ackTimeoutMs: integer(env.WHATSAPP_ACK_TIMEOUT_MS, 5000),
    maxImageBytes: integer(env.WHATSAPP_MAX_IMAGE_BYTES, 5 * 1024 * 1024),
    logLevel: (env.WHATSAPP_LOG_LEVEL || 'info').toLowerCase(),
  };
  return config;
}

function validateConfig(config) {
  const errors = [];
  if (!config.apiKey) errors.push('WHATSAPP_API_KEY is required');
  if (!Number.isInteger(config.port) || config.port <= 0 || config.port > 65535) {
    errors.push('WHATSAPP_SERVICE_PORT is invalid');
  }
  if (!config.dryRun && !/^[0-9]{8,15}$/.test(config.target)) {
    errors.push('WHATSAPP_TARGET_NUMBER must be 8-15 digits in live mode');
  }
  if (config.ackTimeoutMs < 0) errors.push('WHATSAPP_ACK_TIMEOUT_MS cannot be negative');
  if (config.maxImageBytes < 1) errors.push('WHATSAPP_MAX_IMAGE_BYTES must be positive');
  return errors;
}

module.exports = { ROOT, loadConfig, validateConfig, normalizeTarget, bool, integer };
