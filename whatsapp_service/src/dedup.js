'use strict';

const fs = require('node:fs');
const path = require('node:path');

const MAX_AGE_MS = 7 * 24 * 60 * 60 * 1000;
const MAX_ENTRIES = 5000;

class DispatchLedger {
  constructor(filePath) {
    this.filePath = filePath;
    this.entries = this._load();
  }

  _load() {
    try {
      const parsed = JSON.parse(fs.readFileSync(this.filePath, 'utf8'));
      return parsed && typeof parsed.entries === 'object' ? parsed.entries : {};
    } catch (error) {
      if (error.code === 'ENOENT') return {};
      throw new Error(`cannot read dispatch ledger ${this.filePath}: ${error.message}`);
    }
  }

  _persist() {
    const now = Date.now();
    const kept = Object.entries(this.entries)
      .filter(([, value]) => now - Date.parse(value.at || 0) < MAX_AGE_MS)
      .slice(-MAX_ENTRIES);
    this.entries = Object.fromEntries(kept);
    fs.mkdirSync(path.dirname(this.filePath), { recursive: true });
    const temporary = `${this.filePath}.tmp`;
    fs.writeFileSync(temporary, `${JSON.stringify({ entries: this.entries }, null, 2)}\n`);
    fs.renameSync(temporary, this.filePath);
  }

  get(incidentId) {
    return this.entries[incidentId] || null;
  }

  record(incidentId, data) {
    this.entries[incidentId] = { ...data, at: new Date().toISOString() };
    this._persist();
  }

  updateAck(incidentId, ack) {
    if (!this.entries[incidentId]) return;
    this.entries[incidentId].ack = ack;
    this.entries[incidentId].delivered = ack >= 2;
    this._persist();
  }

  prune() {
    this._persist();
  }
}

module.exports = { DispatchLedger };
