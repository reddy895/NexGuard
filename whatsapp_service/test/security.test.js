'use strict';

const test = require('node:test');
const assert = require('node:assert/strict');
const { isAuthorized, safeEqual } = require('../src/security');

test('compares keys safely', () => {
  assert.equal(safeEqual('abc', 'abc'), true);
  assert.equal(safeEqual('abc', 'abd'), false);
  assert.equal(safeEqual('abc', 'abcd'), false);
  assert.equal(safeEqual('', ''), false);
});

test('authorization requires a non-empty configured key', () => {
  assert.equal(isAuthorized('abc', 'abc'), true);
  assert.equal(isAuthorized('abc', ''), false);
  assert.equal(isAuthorized(undefined, 'abc'), false);
});
