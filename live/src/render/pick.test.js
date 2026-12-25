// Anamnesis, (c) 2026 Team Sacred_coders. See LICENSE.
// Run with: npm test. The avatar's choice of character and the lip measure.
import { test } from 'node:test';
import assert from 'node:assert/strict';
import { readFileSync } from 'node:fs';
import { pick } from './film.js';
import { lipGap } from '../capture/face.js';

const cast = JSON.parse(readFileSync(new URL('../../public/characters/manifest.json', import.meta.url))).characters;
const look = { skin: [197, 149, 117], hair: [50, 39, 33], hairLen: 1, gender: 1, beard: 1 };

test('the character matches gender, beard and hair, and a chosen one wins', () => {
  assert.equal(pick(cast, look).id, 'm_beard_dream2');
  assert.equal(pick(cast, { ...look, gender: 2, beard: 0, hairLen: 2 }).gender, 2);
  assert.equal(pick(cast, { ...look, beard: 0 }).beard, 0);
  assert.equal(pick(cast, look, 'f_bun_dream2').id, 'f_bun_dream2');
});

test('the lip gap is 0 for closed lips and grows as they part', () => {
  const face = (gap) => { const L = new Float32Array(478 * 3); L[10 * 3 + 1] = 0.2; L[152 * 3 + 1] = 0.8; L[13 * 3 + 1] = 0.6; L[14 * 3 + 1] = 0.6 + gap; return { landmarks: L }; };
  assert.equal(lipGap(face(0)), 0);
  assert.ok(lipGap(face(0.02)) > 0.1 && lipGap(face(0.02)) < lipGap(face(0.05)));
  assert.equal(lipGap(face(0.3)), 1);
});

test('a video message survives its trip through the QR text', async () => {
  const { packMessage, unpackMessage, toText } = await import('../message/message.js');
  const text = 'नमस्ते! Hello, ನಮಸ್ಕಾರ. This is the whole message.';
  const bytes = await packMessage({ look: { ...look, eye: [70, 45, 30], shirt: [52, 82, 128], faceRatio: 0.78 }, text, mood: 2, lang: 1 });
  const back = await unpackMessage(bytes);
  assert.equal(back.text, text);
  assert.equal(back.mood, 2);
  assert.equal(back.lang, 1);
  assert.match(toText(bytes), /^[\w-]+$/);
});
