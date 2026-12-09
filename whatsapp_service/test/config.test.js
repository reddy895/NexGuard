'use strict';

const test = require('node:test');
const assert = require('node:assert/strict');
const { loadConfig, validateConfig, normalizeTarget } = require('../src/config');

test('defaults are safe and dry-run', () => {
  const config = loadConfig({});
  assert.equal(config.dryRun, true);
  assert.equal(config.port, 8001);
  assert.equal(config.host, '127.0.0.1');
});

test('live mode requires a valid target number', () => {
  const config = loadConfig({ WHATSAPP_DRY_RUN: 'false', WHATSAPP_API_KEY: 'k' });
  const errors = validateConfig(config);
  assert.ok(errors.some((error) => error.includes('WHATSAPP_TARGET_NUMBER')));
  const fixed = { ...config, target: '919876543210' };
  assert.deepEqual(validateConfig(fixed), []);
});

test('target normalization strips formatting', () => {
  assert.equal(normalizeTarget('+91 98765-43210'), '919876543210');
});

test('invalid boolean is rejected', () => {
  assert.throws(() => loadConfig({ WHATSAPP_DRY_RUN: 'maybe' }), /invalid boolean/);
});
