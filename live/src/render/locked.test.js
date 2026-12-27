// Anamnesis, (c) 2026 Team Sacred_coders. See LICENSE.
import test from 'node:test';
import assert from 'node:assert/strict';
import { createCipheriv, randomBytes } from 'node:crypto';
import { siteKey, unlock } from './locked.js';
import { facePart } from '../../scripts/face-part.mjs';

const key = randomBytes(16).toString('base64url');
const plain = randomBytes(5000);
function lock(name) {
  const iv = randomBytes(12), c = createCipheriv('aes-128-gcm', Buffer.from(key, 'base64url'), iv);
  c.setAAD(Buffer.from(name));
  return new Uint8Array(Buffer.concat([iv, c.update(plain), c.final(), c.getAuthTag()]));
}

test('the site opens a locked network; another address, a swapped file or a changed byte does not', async () => {
  const b = lock('face_draw');
  const part = facePart(key, 'https://Team.example', '/app/'); // browsers write addresses in small letters
  const k = await siteKey(part, 'https://team.example/app/');
  assert.deepEqual(Buffer.from(await unlock(b, 'face_draw', k)), plain);
  await assert.rejects(unlock(b, 'face_draw', await siteKey(part, 'https://copy.example/app/')));
  await assert.rejects(unlock(b, 'face_photo', k));
  b[100] ^= 1;
  await assert.rejects(unlock(b, 'face_draw', k));
});

test('the key is not in the page as it is, and scripts cannot read it back', async () => {
  const part = facePart(key, 'https://team.example', '/');
  assert.notEqual(Buffer.from(part, 'base64').toString('base64url'), key);
  await assert.rejects(crypto.subtle.exportKey('raw', await siteKey(part, 'https://team.example/')));
  assert.equal(await siteKey(), null); // a copy of the repository has no key
  assert.throws(() => facePart('short', 'https://team.example', '/'));
});
