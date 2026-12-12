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

const SEVERITY_HEADERS = Object.freeze({
  LOW: 'NEXGUARD — LOW SEVERITY ACCIDENT ALERT',
  MODERATE: 'NEXGUARD — MODERATE ACCIDENT ALERT',
  HIGH: 'NEXGUARD — HIGH SEVERITY ACCIDENT ALERT',
  CRITICAL: 'NEXGUARD — CRITICAL EMERGENCY ALERT',
  UNKNOWN: 'NEXGUARD — ACCIDENT ALERT',
  SUSPECTED: 'NEXGUARD — ACCIDENT ALERT',
});

const DEMO_SEVERITY_HEADERS = Object.freeze({
  LOW: 'NEXGUARD LOW SEVERITY ALERT',
  MODERATE: 'NEXGUARD MODERATE ACCIDENT ALERT',
  HIGH: 'NEXGUARD HIGH SEVERITY EMERGENCY ALERT',
  CRITICAL: 'NEXGUARD CRITICAL EMERGENCY DEMO ALERT',
  UNKNOWN: 'NEXGUARD DEMO SCENARIO ALERT',
});

const SEVERITY_DISPLAY = Object.freeze({
  LOW: 'LEVEL 1 — LOW',
  MODERATE: 'LEVEL 2 — MODERATE',
  HIGH: 'LEVEL 3 — HIGH',
  CRITICAL: 'LEVEL 4 — CRITICAL',
  SUSPECTED: 'SUSPECTED',
  UNKNOWN: 'UNKNOWN',
});

const SEVERITY_ACTIONS = Object.freeze({
  LOW: 'Verify minor collision on CCTV feed and monitor traffic clearance.',
  MODERATE: 'Verify incident on live feed and dispatch traffic response unit.',
  HIGH: 'Prioritize immediate CCTV verification and dispatch emergency response units.',
  CRITICAL: 'CRITICAL PRIORITY: Verify multi-vehicle/severe collision immediately and dispatch emergency services.',
  SUSPECTED: 'Inspect live feed to verify suspected traffic anomaly before dispatching.',
  UNKNOWN: 'Please verify the incident and take appropriate action.',
});

function formatOptionalConfidence(confidence) {
  if (confidence === undefined || confidence === null || confidence === '') return 'Under evaluation';
  const num = Number(confidence);
  if (!Number.isFinite(num) || num < 0 || num > 1) return 'Under evaluation';
  return `${Math.round(num * 100)}%`;
}

function formatIncidentMessage(incident) {
  if (!incident || !incident.incident_id) {
    throw new Error('Incident payload missing required incident_id');
  }
  const severityKey = String(incident.severity || 'UNKNOWN').trim().toUpperCase();
  const isDemo = incident.is_demo_scenario === true || incident.is_demo_scenario === 'true';
  const headerMap = isDemo ? DEMO_SEVERITY_HEADERS : SEVERITY_HEADERS;
  const header = headerMap[severityKey] || headerMap.UNKNOWN;
  const severityLabel = SEVERITY_DISPLAY[severityKey] || SEVERITY_DISPLAY.UNKNOWN;
  const isEscalation = incident.is_escalation === true || incident.is_escalation === 'true';
  const prevSev = incident.previous_severity ? String(incident.previous_severity).trim().toUpperCase() : null;

  const cameraId = incident.camera_id || 'CAM-01';
  const trackText = formatTrackIds(incident);
  const confText = formatConfidencePercent(incident.confidence);
  const sevConfText = formatOptionalConfidence(incident.severity_confidence);
  const damageText = incident.damage_assessment ? String(incident.damage_assessment) : 'UNKNOWN';
  const dmgConfNum = Number(incident.damage_confidence);
  const damageLine = (
    Number.isFinite(dmgConfNum) && dmgConfNum > 0 && dmgConfNum <= 1 && damageText !== 'UNKNOWN'
      ? `${damageText} (${Math.round(dmgConfNum * 100)}%)`
      : damageText
  );
  const location = incident.camera_location || 'Configured camera location';
  const timestamp = incident.timestamp || new Date().toISOString().replace('T', ' ').slice(0, 19);
  const actionText = (
    incident.recommended_action && String(incident.recommended_action).trim()
      ? String(incident.recommended_action).trim()
      : (SEVERITY_ACTIONS[severityKey] || SEVERITY_ACTIONS.UNKNOWN)
  );

  const demoLines = isDemo
    ? [
        `[JUDGE DEMO — ${String(incident.footage_type || 'REAL').toUpperCase()} FOOTAGE | Scenario: ${incident.scenario_id || 'DEMO'}]`,
        `AI Prediction: ${incident.ai_prediction_severity || severityKey}${incident.prediction_agreement ? ` (${incident.prediction_agreement})` : ''}`,
        `Human-Reviewed Label: ${incident.human_reviewed_label || severityKey}`,
        ...(incident.source_license ? [`Source License: ${incident.source_license}`] : []),
      ]
    : [
        isEscalation && prevSev
          ? `SEVERITY ESCALATION: Incident upgraded from ${prevSev} to ${severityKey}.`
          : 'An accident has been detected.',
      ];

  const lines = [
    header,
    '',
    ...demoLines,
    '',
    `Incident ID: ${incident.incident_id}`,
    `Severity Level: ${severityLabel}`,
    `Camera ID: ${cameraId}`,
    `Location: ${location}`,
    `Vehicle Track ID: ${trackText}`,
    '',
    `Accident Confidence: ${confText}`,
    `Severity Confidence: ${sevConfText}`,
    `Damage Assessment: ${damageLine}`,
    `Timestamp: ${timestamp}`,
    '',
    'Evidence: Accident snapshot attached.',
    `Action: ${actionText}`,
  ];
  return lines.join('\n');
}

module.exports = {
  SEVERITY_HEADERS,
  DEMO_SEVERITY_HEADERS,
  SEVERITY_DISPLAY,
  formatConfidencePercent,
  formatOptionalConfidence,
  formatTrackIds,
  formatIncidentMessage,
};
