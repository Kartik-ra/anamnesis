// Anamnesis, (c) 2026 Team Sacred_coders. See LICENSE.
// The key of the locked networks, mixed with the address of the site it is built for (read back by src/render/locked.js).
import { createHash } from 'node:crypto';

export function facePart(key, origin, base) {
  const raw = Buffer.from(key.trim(), 'base64url');
  if (raw.length !== 16) throw new Error('ANAMNESIS_FACE_KEY is not a key made by scripts/lock-models.mjs');
  const mask = createHash('sha256').update('anamnesis face ' + origin.toLowerCase() + base).digest();
  return Buffer.from(raw.map((b, i) => b ^ mask[i])).toString('base64');
}
