// Anamnesis, (c) 2026 Team Sacred_coders. See LICENSE.
import test from 'node:test';
import assert from 'node:assert/strict';
import { LastMinute, rateY, matchY } from './graph.js';

test('live graph: keeps one minute, however long the call is', () => {
  const g = new LastMinute();
  for (let t = 0; t < 3_600_000; t += 500) g.add(t, { sent: 3000, limit: 8000, match: 90 });
  assert.equal(g.points.length, 121);
  assert.equal(g.near(1000).t, g.now);
  assert.equal(g.near(0).t, g.now - 60_000);
});

test('live graph: nothing measured is a gap, not a zero', () => {
  const g = new LastMinute();
  [90, 91, null, null, 80, 81].forEach((match, i) => g.add(i * 500, { sent: 3000, limit: 8000, match }));
  assert.equal(g.line('match', matchY).match(/M/g).length, 2);
  assert.equal(g.line('still', matchY), '');
});

test('live graph: every value stays inside its own plot', () => {
  for (const b of [0, 1, 3000, 2e6, 1e9]) assert.ok(rateY(b) >= rateY(2e6) && rateY(b) <= rateY(0) && rateY(b) < matchY(100));
  assert.ok(rateY(3000) < rateY(1000) && matchY(90) < matchY(50));
});
