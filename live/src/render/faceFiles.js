// Anamnesis, (c) 2026 the Anamnesis team. See LICENSE.
// Finding and opening the files of the realistic face, for the page and for its network thread.
import { asset } from '../base.js';
import { unlock } from './locked.js';

export const LOCKED = '.locked'; // published encrypted: locked.js

// True if the file is really there: a development server answers with a web page when it is not.
export async function fileExists(url) {
  const r = await fetch(url, { method: 'HEAD' }).catch(() => null);
  return !!r?.ok && !(r.headers.get('content-type') || '').includes('text/html');
}

export async function openLocked(name, key) {
  const r = await fetch(asset(`models/${name}.onnx${LOCKED}`));
  if (!r.ok) throw new Error('network file missing');
  return unlock(new Uint8Array(await r.arrayBuffer()), name, key);
}
