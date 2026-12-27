// Anamnesis, (c) 2026 Team Sacred_coders. See LICENSE.
import test from 'node:test';
import assert from 'node:assert/strict';
import { packStory, readStory } from './storyFile.js';

const bytes = (n, k) => Uint8Array.from({ length: n }, (_, i) => (i * k + 3) & 255);
const story = {
  seconds: 41.2, width: 640, height: 480,
  pictures: [{ t: 0, data: bytes(20_000, 7) }, { t: 9000, data: bytes(300, 5) }],
  motion: Array.from({ length: 400 }, (_, i) => ({ t: i * 83, data: bytes(12 + (i % 30), i) })),
  voice: Array.from({ length: 680 }, (_, i) => bytes(50 + (i % 20), i)),
};

test('a story file gives back exactly what went in', async () => {
  const b = await packStory(story), s = await readStory(b);
  for (const k of ['seconds', 'width', 'height', 'pictures', 'motion', 'voice']) assert.deepEqual(s[k], story[k]);
  const content = [...story.pictures, ...story.motion].reduce((n, p) => n + p.data.length, 0) + story.voice.reduce((n, v) => n + v.length, 0);
  assert.ok(b.length - content < 1800, `${b.length - content} bytes of wrapping`);
});

test('a changed, cut or invented file is refused', async () => {
  const b = await packStory(story);
  for (let k = 0; k < 300; k++) {
    const c = b.slice(0, k % 3 ? b.length : (k * 97) % b.length);
    if (k % 3) c[(k * 7919) % c.length] ^= 1 + (k % 200);
    await assert.rejects(readStory(c));
  }
  await assert.rejects(readStory(new Uint8Array(100)));
});
