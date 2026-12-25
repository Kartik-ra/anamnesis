// Anamnesis, (c) 2026 Team Sacred_coders. See LICENSE.
import { test } from 'node:test';
import assert from 'node:assert/strict';
import { interval, summarise } from './viewerStats.js';

test('viewer statistics average per person first and give a t interval', () => {
  const r = interval([0, 0.5, 1], 0, 1);
  assert.equal(r.mean, 0.5);
  assert.equal(r.low, 0); // 0.5 - 4.30 * 0.5 / sqrt(3) is below the scale
  const q = interval([3, 4, 3, 4], 1, 5);
  assert.ok(Math.abs(q.high - (3.5 + (3.18 * Math.sqrt(1 / 3)) / 2)) < 1e-9);
  const s = summarise([
    { single: [{ shown: 'computer', quality: 4, guess: 'camera' }, { shown: 'camera', quality: 5, guess: 'camera' }], pair: [{ right: true }, { right: false }] },
    { single: [{ shown: 'computer', quality: 2, guess: 'computer' }, { shown: 'camera', quality: 5, guess: 'computer' }], pair: [{ right: true }, { right: true }] }]);
  assert.equal(s.qualityAnamnesis.mean, 3);
  assert.equal(s.qualityCamera.mean, 5);
  assert.equal(s.anamnesisTakenForCamera.mean, 0.5);
  assert.equal(s.pairWrong.mean, 0.25);
  assert.equal(summarise([]).pairWrong, null);
});
