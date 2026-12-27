// Anamnesis, (c) 2026 the Anamnesis team. See LICENSE.
import { loadToonNet, stylize, toonNetBackend } from './toonEngine.js';

self.onmessage = async ({ data: m }) => {
  try {
    if (m.op === 'load') self.postMessage({ id: m.id, out: (await loadToonNet()) && toonNetBackend() });
    else {
      const out = (await stylize(m.picture, m.W, m.H)).transferToImageBitmap();
      m.picture.close();
      self.postMessage({ id: m.id, out }, [out]);
    }
  } catch (e) { self.postMessage({ id: m.id, error: String(e?.message || e) }); }
};
