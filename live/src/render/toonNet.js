// Anamnesis, (c) 2026 the Anamnesis team. See LICENSE.
// The page's side of the cartoon network (toonEngine.js). It runs in a thread of its own, so the call goes on while it paints.
let worker = null, loading = null, backend = '', n = 0;
const waiting = new Map();

function ask(m, move = []) {
  worker ||= Object.assign(new Worker(new URL('./toonNetWorker.js', import.meta.url), { type: 'module' }), {
    onmessage({ data }) { const w = waiting.get(data.id); waiting.delete(data.id); if (data.error) w?.reject(new Error(data.error)); else w?.resolve(data.out); },
    onerror(e) { for (const w of waiting.values()) w.reject(new Error('cartoon network: ' + (e.message || 'thread stopped'))); waiting.clear(); },
  });
  return new Promise((resolve, reject) => { waiting.set(++n, { resolve, reject }); worker.postMessage({ ...m, id: n }, move); });
}

export const toonNetBackend = () => backend;

// Resolves to true when the model is loaded, false when it is missing or cannot run here.
export function loadToonNet() {
  loading ||= ask({ op: 'load' }).then((b) => { backend = b || ''; return !!b; }, (e) => { console.warn('toon net', e); return false; });
  return loading;
}

// Cartoon of a picture, same size: something that can be drawn on a canvas.
export async function stylize(src, W, H) {
  const picture = await createImageBitmap(src);
  return ask({ op: 'paint', picture, W, H }, [picture]);
}
