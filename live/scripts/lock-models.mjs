// Anamnesis, (c) 2026 Team Sacred_coders. See LICENSE.
// Encrypts the networks of the realistic face, so they can be published without being readable:
//   node scripts/lock-models.mjs
// The key is kept in face-key.txt, which stays out of the repository. The site's build needs it as ANAMNESIS_FACE_KEY.
import { readFileSync, writeFileSync, existsSync } from 'node:fs';
import { createCipheriv, randomBytes } from 'node:crypto';

const here = (p) => new URL('../' + p, import.meta.url);
const file = here('face-key.txt');
const old = existsSync(file) ? readFileSync(file, 'utf8').trim() : null;
const key = old || randomBytes(16).toString('base64url');
for (const name of ['motion_fast', 'face_photo', 'face_draw', 'stitching']) {
  const iv = randomBytes(12);
  const c = createCipheriv('aes-128-gcm', Buffer.from(key, 'base64url'), iv);
  c.setAAD(Buffer.from(name));
  const body = Buffer.concat([c.update(readFileSync(here(`public/models/${name}.onnx`))), c.final()]);
  writeFileSync(here(`public/models/${name}.onnx.locked`), Buffer.concat([iv, body, c.getAuthTag()]));
  console.log(name, body.length + 28, 'bytes');
}
if (!old) writeFileSync(file, key);
console.log(old ? 'locked with the key in face-key.txt' : 'new key written to face-key.txt');
