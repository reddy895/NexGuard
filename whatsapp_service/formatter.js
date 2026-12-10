'use strict';

function formatConfidencePercent(confidence) {
  const num = Number(confidence);
  if (!Number.isFinite(num) || num < 0 || num > 1) {
    throw new Error(`Invalid confidence value (expected 0..1): ${confidence}`);
  }
  return `${Math.round(num * 100)}%`;
}

function formatTrackIds(incident) {
  if (incident.vehicle_track_id !== undefined && incident.vehicle_track_id !== null && String(incident.vehicle_track_id).trim() !== '') {
    return String(incident.vehicle_track_id).trim();
  }
  const rawList = incident.involved_track_ids;
  if (Array.isArray(rawList) && rawList.length > 0) {
    return rawList.map((id) => String(id).padStart(2, '0')).join(', ');
  }
  if (typeof rawList === 'string' && rawList.trim()) {
    try {
      const parsed = JSON.parse(rawList);
      if (Array.isArray(parsed) && parsed.length > 0) {
        return parsed.map((id) => String(id).padStart(2, '0')).join(', ');
      }
    } catch (_) {
      return rawList.trim();
    }
  }
  return 'N/A';
}

function formatIncidentMessage(incident) {
  if (!incident || !incident.incident_id) {
    throw new Error('Incident payload missing required incident_id');
  }
  const cameraId = incident.camera_id || 'CAM-01';
  const trackText = formatTrackIds(incident);
  const confText = formatConfidencePercent(incident.confidence);
  const damageText = incident.damage_assessment ? String(incident.damage_assessment) : 'UNKNOWN';
  const location = incident.camera_location || 'Configured camera location';
  const timestamp = incident.timestamp || new Date().toISOString().replace('T', ' ').slice(0, 19);

  return [
    'NEXGUARD — ACCIDENT ALERT',
    '',
    'An accident has been detected.',
    '',
    `Incident ID: ${incident.incident_id}`,
    `Camera ID: ${cameraId}`,
    `Vehicle Track ID: ${trackText}`,
    '',
    `Accident Confidence: ${confText}`,
    `Damage Assessment: ${damageText}`,
    '',
    `Location: ${location}`,
    `Timestamp: ${timestamp}`,
    '',
    'Evidence: Accident snapshot attached.',
    '',
    'Please verify the incident and take appropriate action.',
  ].join('\n');
}

module.exports = {
  formatConfidencePercent,
  formatTrackIds,
  formatIncidentMessage,
};
