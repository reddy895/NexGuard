'use strict';

function requireString(payload, field) {
  const value = payload[field];
  if (typeof value !== 'string' || value.trim() === '') {
    throw new Error(`missing required field: ${field}`);
  }
  return value.trim();
}

function formatIncident(payload) {
  if (!payload || typeof payload !== 'object') throw new Error('payload must be an object');
  const incidentId = requireString(payload, 'incident_id');
  const cameraId = requireString(payload, 'camera_id');
  const timestamp = requireString(payload, 'timestamp');
  const classification = requireString(payload, 'classification');
  const confidence = Number(payload.confidence);
  if (!Number.isFinite(confidence) || confidence < 0 || confidence > 1) {
    throw new Error('confidence must be between 0 and 1');
  }
  const percent = (confidence * 100).toFixed(1);
  const location = typeof payload.location === 'string' && payload.location.trim()
    ? payload.location.trim()
    : 'unknown location';
  const lines = [
    '[NEXGUARD ALERT]',
    `Incident: ${incidentId}`,
    `Camera: ${cameraId}`,
    `Location: ${location}`,
    `Time: ${timestamp}`,
    `Class: ${classification}`,
    `Confidence: ${percent}%`,
  ];
  if (payload.notes && String(payload.notes).trim()) {
    lines.push(`Notes: ${String(payload.notes).trim().slice(0, 600)}`);
  }
  return lines.join('\n');
}

module.exports = { formatIncident };
