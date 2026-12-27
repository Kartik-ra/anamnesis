// Anamnesis, (c) 2026 the Anamnesis team. See LICENSE.
import test from 'node:test';
import assert from 'node:assert/strict';
import { tamed } from '../codec/faceProfile.js';
import { follow, followedBox, steadied, FREE, FREE_SIZE } from './follow.js';

const v = (x, y, s) => { const a = new Float32Array(96); a[0] = x; a[1] = y; a[3] = s; a[4] = 0.3; return a; };

test('small movements stay in the picture, a shaking or approaching camera does not', () => {
  assert.deepEqual(follow([0, 0, 0], v(0.1, -0.1, 0.05)), [0, 0, 0]);
  let at = [0, 0, 0], most = 0, jump = 0, last = v(0, 0, 0);
  for (let t = 0; t < 20; t += 1 / 30) {
    const now = v(1.2 * Math.sin(t), 0.9 * Math.sin(1.7 * t), 0.4 * Math.sin(0.5 * t));
    at = follow(at, now);
    const s = steadied(now, at);
    most = Math.max(most, Math.abs(s[0]) - FREE, Math.abs(s[1]) - FREE, Math.abs(s[3]) - FREE_SIZE);
    jump = Math.max(jump, Math.abs(s[0] - last[0]));
    assert.ok(Math.abs(s[4] - 0.3) < 1e-6);
    last = s;
  }
  assert.ok(most < 1e-6 && jump < 0.06, `${most} ${jump}`);
});

test('the moved square holds the face where the photo has it', () => {
  const box = { x: 100, y: 50, side: 300 }, mu = [260, 190], b = followedBox(box, [0.5, -0.25, Math.log(1.2)], mu, 80);
  const face = [mu[0] + 0.5 * 80, mu[1] - 0.25 * 80]; // where the middle of the face is now
  assert.ok(Math.abs((face[0] - b.x) / b.side - (mu[0] - box.x) / box.side) < 1e-9);
  assert.ok(Math.abs((face[1] - b.y) / b.side - (mu[1] - box.y) / box.side) < 1e-9);
  assert.ok(Math.abs(b.side - 360) < 1e-9);
});

test('the drawn head turns like the real one near the photo, and less and less beyond', () => {
  const at = (yaw) => { const a = new Float32Array(69); a[1] = yaw; return tamed(a, new Float32Array(69))[1]; };
  assert.equal(at(8), 8);
  assert.equal(at(-8), -8);
  for (let y = 1, last = 0; y <= 45; y++) { const now = at(y); assert.ok(now >= last && now < 17.001 && Math.abs(at(-y) + now) < 1e-5); last = now; }
});
