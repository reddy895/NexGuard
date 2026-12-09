'use strict';

const crypto = require('node:crypto');

function safeEqual(provided, expected) {
  if (typeof provided !== 'string' || typeof expected !== 'string' || expected.length === 0) {
    return false;
  }
  const left = Buffer.from(provided);
  const right = Buffer.from(expected);
  if (left.length !== right.length) return false;
  return crypto.timingSafeEqual(left, right);
}

function isAuthorized(headerValue, expectedKey) {
  return safeEqual(headerValue, expectedKey);
}

function requireApiKey(expectedKey) {
  return (req, res, next) => {
    if (!isAuthorized(req.get('x-api-key'), expectedKey)) {
      res.status(401).json({ ok: false, error: 'invalid or missing X-API-Key' });
      return;
    }
    next();
  };
}

module.exports = { safeEqual, isAuthorized, requireApiKey };
