'use strict';

function formatConfidencePercent(confidence) {
  const num = Number(confidence);
  if (!Number.isFinite(num) || num < 0 || num > 1) {
    throw new Error(`Invalid confidence value (expected 0..1): ${confidence}`);
  }
  return `${Math.round(num * 100)}%`;
}

function formatIncidentMessage(incident) {
  if (!incident || !incident.incident_id) {
    throw new Error('Incident payload missing required incident_id');
  }
  const cameraId = incident.camera_id || 'CAM-01';
  const location = incident.camera_location || 'Configured camera location';
  const confText = formatConfidencePercent(incident.confidence);
  const timestamp = incident.timestamp || new Date().toISOString().replace('T', ' ').slice(0, 19);

  return [
    'NEXGUARD EMERGENCY ALERT',
    '',
    'Potential road accident detected.',
    '',
    `Incident: ${incident.incident_id}`,
    `Camera: ${cameraId}`,
    `Location: ${location}`,
    `Confidence: ${confText}`,
    `Timestamp: ${timestamp}`,
    '',
    'Please verify and respond immediately.',
  ].join('\n');
}

module.exports = {
  formatConfidencePercent,
  formatIncidentMessage,
};
