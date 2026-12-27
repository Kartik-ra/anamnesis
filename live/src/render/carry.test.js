// Anamnesis, (c) 2026 the Anamnesis team. See LICENSE.
import test from 'node:test';
import assert from 'node:assert/strict';
import { carried, Pace } from './carry.js';

const v = (o = {}) => { const a = new Float32Array(69); a[5] = 1.4; for (const [i, x] of Object.entries(o)) a[i] = x; return a; };

test('the head follows the numbers between two drawn pictures, but never far', () => {
  const still = carried(v(), v());
  assert.deepEqual([still.dx, still.dy, still.turn, still.grow], [0, 0, 0, 1]);
  const m = carried(v(), v({ 2: 3, 3: 0.04, 5: 1.428 }));
  assert.ok(Math.abs(m.dx - 0.02) < 1e-6 && Math.abs(m.turn - 0.05236) < 1e-4 && Math.abs(m.grow - 1.02) < 1e-4);
  const far = carried(v(), v({ 2: -40, 3: 1, 4: -1, 5: 2.2 }));
  assert.ok(far.dx === 0.05 && far.dy === -0.05 && far.turn === -0.09 && far.grow === 1.05);
});

const run = (p, from, to, every) => { let ok = true; for (let t = from; t <= to; t += 16) { if (every && t % every < 16) p.drew(t); ok = p.look(t); if (!ok) return t; } return ok; };

test('a network that draws often enough stays, a slow or hanging one is noticed within seconds', () => {
  assert.equal(run(new Pace(), 0, 20_000, 300), true);
  const slow = run(new Pace(), 0, 20_000, 1500), hangs = run(new Pace(), 0, 20_000, 0);
  assert.ok(slow <= 4100 && hangs <= 4100, `${slow} ${hangs}`);
});

test('a pause is not counted as slowness', () => {
  const p = new Pace();
  run(p, 0, 6000, 300);
  assert.equal(p.look(60_000), true);
  assert.equal(p.look(60_016), true);
});
