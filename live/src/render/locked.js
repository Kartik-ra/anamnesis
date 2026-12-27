// Anamnesis, (c) 2026 the Anamnesis team. See LICENSE.
// The networks of the realistic face are published encrypted (scripts/lock-models.mjs, AES-128-GCM).
// The published site can open them; a copy of the repository cannot. The key is never in the repository: the site's
// build gets it from a secret and mixes it with the site's own address (vite.config.js), so it is not readable in the
// page's code and does not work from another address. It cannot be perfect: what a browser can open, an expert can too.
/* global __FACE_PART__ */
const part = typeof __FACE_PART__ === 'undefined' ? null : __FACE_PART__;
const bytesOf = (b64) => Uint8Array.from(atob(b64), (c) => c.charCodeAt(0));

export async function siteKey(mixed = part, place = globalThis.location?.origin + import.meta.env?.BASE_URL) {
  if (!mixed) return null;
  const mask = new Uint8Array(await crypto.subtle.digest('SHA-256', new TextEncoder().encode('anamnesis face ' + place)));
  const raw = bytesOf(mixed).map((b, i) => b ^ mask[i]);
  const key = await crypto.subtle.importKey('raw', raw, 'AES-GCM', false, ['decrypt']); // false: scripts cannot read it back
  raw.fill(0);
  return key;
}

export async function unlock(bytes, name, key) {
  const how = { name: 'AES-GCM', iv: bytes.subarray(0, 12), additionalData: new TextEncoder().encode(name) };
  return new Uint8Array(await crypto.subtle.decrypt(how, key, bytes.subarray(12)));
}
