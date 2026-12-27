// Anamnesis, (c) 2026 the Anamnesis team. See LICENSE.
import { test } from 'node:test';
import assert from 'node:assert/strict';
import { shaped } from './pixelcall.js';

test('video keeps the shape of the camera, also of a phone held upright', () => {
  const r = { w: 640, h: 480, fps: 30 };
  assert.deepEqual(shaped(r, 640, 480), r);
  const tall = shaped(r, 480, 640);
  assert.deepEqual([tall.w, tall.h], [480, 640]);
  for (const [w, h] of [[1280, 720], [720, 1280], [640, 360]]) {
    const s = shaped(r, w, h);
    assert.ok(Math.abs(s.w / s.h - w / h) < 0.02 && s.w % 2 === 0 && s.h % 2 === 0 && s.w * s.h < 1.05 * 640 * 480);
  }
});
