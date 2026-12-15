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

const SEVERITY_ROUTING_TABLE = Object.freeze({
  LOW: { tier: 'LOW', envKey: 'WHATSAPP_LOW_TARGET', configField: 'lowTarget', defaultTarget: '919380844493' },
  MODERATE: { tier: 'MODERATE', envKey: 'WHATSAPP_MODERATE_TARGET', configField: 'moderateTarget', defaultTarget: '919448186093' },
  HIGH: { tier: 'HIGH', envKey: 'WHATSAPP_HIGH_TARGET', configField: 'highTarget', defaultTarget: '919591152862' },
  CRITICAL: { tier: 'HIGH', envKey: 'WHATSAPP_HIGH_TARGET', configField: 'highTarget', defaultTarget: '919591152862' },
});

function validateRecipient(target, fieldName = 'WHATSAPP_TARGET') {
  if (!target || /x/i.test(target)) {
    return { valid: false, reason: `${fieldName} is unset or still contains placeholder digits (e.g. 91XXXXXXXXXX)` };
  }
  if (!/^\d{8,15}$/.test(target)) {
    return { valid: false, reason: `${fieldName} must be 8-15 digits in international format, got ${JSON.stringify(target)}` };
  }
  return {
    valid: true,
    chatId: `${target}@c.us`,
    digits: target,
    display: formatInternationalPhone(target),
  };
}

function resolveSeverityRouting(severity, config = {}, options = {}) {
  const normSeverity = String(severity == null ? '' : severity).trim().toUpperCase() || 'UNKNOWN';
  if (normSeverity === 'UNKNOWN' || normSeverity === 'SUSPECTED') {
    return {
      routable: false,
      tier: 'UNKNOWN',
      severity: normSeverity,
      target: '',
      targetDisplay: '',
      fieldName: null,
      validation: { valid: false, reason: `Severity ${normSeverity} is held for review and not routed to an emergency contact.` },
      reason: `Severity ${normSeverity} is not automatically classified or routed as a confirmed accident; recorded for review.`,
    };
  }

  const route = SEVERITY_ROUTING_TABLE[normSeverity];
  if (!route) {
    return {
      routable: false,
      tier: 'UNKNOWN',
      severity: normSeverity,
      target: '',
      targetDisplay: '',
      fieldName: null,
      validation: { valid: false, reason: `Unsupported severity ${normSeverity}; recorded for review.` },
      reason: `Unsupported severity ${normSeverity}; recorded for review without automatic emergency dispatch.`,
    };
  }

  let fieldName = route.envKey;
  const tierConfigured = (config && config[route.configField])
    || (config && config.severityTargets && config.severityTargets[route.tier])
    || '';
  let preferred = tierConfigured || (config && config.target) || '';

  if (options.isDemo && options.demoTarget) {
    preferred = options.demoTarget;
    fieldName = 'WHATSAPP_DEMO_TARGET';
  } else if (options.explicitTarget && !tierConfigured) {
    preferred = options.explicitTarget;
    fieldName = 'INCIDENT_TARGET';
  }

  const normalized = normalizeRecipient(preferred);
  const validation = validateRecipient(normalized, fieldName);
  return {
    routable: true,
    tier: route.tier,
    severity: normSeverity,
    target: normalized,
    targetDisplay: formatInternationalPhone(normalized),
    fieldName,
    validation,
    reason: validation.valid ? null : validation.reason,
  };
}

function loadConfig(env = process.env) {
  const sessionDirRaw = env.WHATSAPP_SESSION_DIR || 'whatsapp_service/session';
  const sessionDir = path.isAbsolute(sessionDirRaw) ? sessionDirRaw : path.resolve(ROOT_DIR, sessionDirRaw);
  const logsDirRaw = env.LOGS_DIR || 'storage/logs';
  const logsDir = path.isAbsolute(logsDirRaw) ? logsDirRaw : path.resolve(ROOT_DIR, logsDirRaw);

  const target = normalizeRecipient(env.WHATSAPP_TARGET || env.WHATSAPP_TARGET_NUMBER || '9591152862');
  const lowTarget = normalizeRecipient(env.WHATSAPP_LOW_TARGET !== undefined ? env.WHATSAPP_LOW_TARGET : SEVERITY_ROUTING_TABLE.LOW.defaultTarget);
  const moderateTarget = normalizeRecipient(env.WHATSAPP_MODERATE_TARGET !== undefined ? env.WHATSAPP_MODERATE_TARGET : SEVERITY_ROUTING_TABLE.MODERATE.defaultTarget);
  const highTarget = normalizeRecipient(env.WHATSAPP_HIGH_TARGET !== undefined ? env.WHATSAPP_HIGH_TARGET : SEVERITY_ROUTING_TABLE.HIGH.defaultTarget);
  const demoTarget = normalizeRecipient(env.WHATSAPP_DEMO_TARGET || '');
  const testMode = parseBool(env.NEXGUARD_TEST_MODE, false);
  const rawProd = env.WHATSAPP_PRODUCTION_DISPATCH;
  const productionDispatchExplicit = rawProd !== undefined && rawProd !== null && String(rawProd).trim() !== '';
  const productionDispatch = testMode ? false : parseBool(rawProd, true);
  const rawDemoLive = env.WHATSAPP_DEMO_ALLOW_LIVE;
  const demoAllowLiveExplicit = rawDemoLive !== undefined && rawDemoLive !== null && String(rawDemoLive).trim() !== '';
  const demoAllowLive = testMode
    ? false
    : (demoAllowLiveExplicit ? parseBool(rawDemoLive, false) : productionDispatch);

  return {
    host: env.WHATSAPP_IPC_HOST || env.WHATSAPP_SERVICE_HOST || '127.0.0.1',
    port: Number(env.WHATSAPP_IPC_PORT || env.WHATSAPP_SERVICE_PORT || 8001),
    apiKey: env.WHATSAPP_API_KEY || env.NEXGUARD_API_KEY || 'change-me-local-ipc-key',
    target,
    targetDisplay: formatInternationalPhone(target),
    lowTarget,
    lowTargetDisplay: formatInternationalPhone(lowTarget),
    moderateTarget,
    moderateTargetDisplay: formatInternationalPhone(moderateTarget),
    highTarget,
    highTargetDisplay: formatInternationalPhone(highTarget),
    severityTargets: {
      LOW: lowTarget,
      MODERATE: moderateTarget,
      HIGH: highTarget,
      CRITICAL: highTarget,
    },
    demoTarget,
    demoTargetDisplay: demoTarget ? formatInternationalPhone(demoTarget) : '',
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
    const rec = validateRecipient(config.target, 'WHATSAPP_TARGET');
    if (!rec.valid) errors.push(rec.reason);
  }
  if (!config.testMode) {
    for (const key of ['LOW', 'MODERATE', 'HIGH']) {
      const route = SEVERITY_ROUTING_TABLE[key];
      const val = config[route.configField];
      if (val !== undefined || config.productionDispatch) {
        const rec = validateRecipient(val, route.envKey);
        if (!rec.valid) errors.push(rec.reason);
      }
    }
  }
  if (config.demoTarget) {
    const demoRec = validateRecipient(config.demoTarget, 'WHATSAPP_DEMO_TARGET');
    if (!demoRec.valid) errors.push(demoRec.reason);
  }
  if (!config.testMode && config.chromePath && !fs.existsSync(config.chromePath)) {
    // Allow Puppeteer default binary if configured chromePath is absent, just record note
  }
  return errors;
}

module.exports = {
  ROOT_DIR,
  SEVERITY_ROUTING_TABLE,
  loadConfig,
  validateConfig,
  normalizeRecipient,
  formatInternationalPhone,
  validateRecipient,
  resolveSeverityRouting,
};

