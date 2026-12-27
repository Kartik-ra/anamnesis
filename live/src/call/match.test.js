// Anamnesis, (c) 2026 the Anamnesis team. See LICENSE.
import test from 'node:test';
import assert from 'node:assert/strict';
import { compareFaces, matchScore, Recent } from './match.js';
import { readControl } from './wire.js';

const face = Float32Array.from({ length: 478 * 3 }, (_, i) => 0.5 + 0.2 * Math.sin(i * 1.7));
const eyes = Math.hypot(face[99] - face[789], face[100] - face[790]);

test('truth meter: the same face scores 100, a wrong one 0', () => {
  assert.equal(matchScore(compareFaces(face, face).error), 100);
  const other = face.map((v, i) => 0.5 + 0.2 * Math.sin(i * 2.9));
  assert.equal(matchScore(compareFaces(face, other).error), 0);
  assert.equal(matchScore(Infinity), 0);
});

test('truth meter: a face to the side is reported as shift, a changed one as error', () => {
  const aside = compareFaces(face, face.map((v, i) => (i % 3 === 0 ? v + 0.05 * eyes : v)));
  assert.ok(aside.error < 1e-5 && Math.abs(aside.shift - 0.05) < 1e-5);
  // Half the points 5 % one way, half the other: no shift, 5 % error, score 50.
  const bent = compareFaces(face, face.map((v, i) => (i % 3 === 0 ? v + (i % 2 ? 0.05 : -0.05) * eyes : v)));
  assert.ok(bent.shift < 1e-5 && Math.abs(bent.error - 0.05) < 1e-5);
  assert.equal(matchScore(bent.error), 50);
  // The size of the face in the picture makes no difference.
  const half = compareFaces(face.map((v) => v / 2), face.map((v, i) => (i % 3 === 0 ? v + (i % 2 ? 0.05 : -0.05) * eyes : v) / 2));
  assert.ok(Math.abs(half.error - bent.error) < 1e-5);
});

test('truth meter: the mean covers the last five checks only', () => {
  const r = new Recent();
  for (const v of [0, 0, 0, 100, 100, 100, 100]) r.add(v);
  assert.equal(r.add(100), 100);
});

test('truth meter: a score from the other side is a whole number from 0 to 100, or nothing', () => {
  assert.deepEqual(readControl('{"match":87}'), { match: 87 });
  for (const v of [101, -1, 5.5, '99', null, [], {}, true]) assert.deepEqual(readControl(JSON.stringify({ match: v })), {});
});
