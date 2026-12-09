'use strict';

const test = require('node:test');
const assert = require('node:assert/strict');
const { formatIncident } = require('../src/formatter');

const payload = {
  incident_id: 'NG-00001',
  camera_id: 'CAM-01',
  location: 'Main junction',
  classification: 'accident',
  confidence: 0.923,
  timestamp: '2026-01-01T10:00:00+00:00',
  notes: 'Two vehicles',
};

test('formats a complete incident', () => {
  const text = formatIncident(payload);
  assert.match(text, /NG-00001/);
  assert.match(text, /Confidence: 92\.3%/);
  assert.match(text, /Two vehicles/);
});

test('rejects invalid confidence and missing id', () => {
  assert.throws(() => formatIncident({ ...payload, confidence: 2 }), /confidence/);
  assert.throws(() => formatIncident({ ...payload, incident_id: '' }), /incident_id/);
});
