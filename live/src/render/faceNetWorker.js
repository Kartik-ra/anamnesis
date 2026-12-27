// Anamnesis, (c) 2026 the Anamnesis team. See LICENSE.
// The thread of the face networks. One engine for the call, and one twin for the truth meter.
import { FaceEngine } from './faceEngine.js';

const S = { x: 0, y: 0, side: 512 }, R = { x: 0, y: 0, side: 256 };
let main = null;
const by = new Map();

const work = {
  async load({ wantDetail }) {
    main = new FaceEngine({ wantDetail, onRead: () => self.postMessage({ canRead: true }) });
    by.set(0, main);
    const ready = await main.load();
    return { ready, detailed: !!main.detailed };
  },
  async twin({ who }) {
    const t = main.twin();
    if (!(await t.load())) return false;
    by.set(who, t);
    return true;
  },
  read: ({ small }) => main.read(small, R),
  photo: ({ who, small, big }) => by.get(who).setPhoto(big, S, [small, R]),
  own: ({ small, big }) => main.setOwn(big, S, [small, R]),
  detail: ({ big, v }) => main.detail(main.look(big, S), v),
  async draw({ who, v, detail }) {
    const e = by.get(who);
    return e && (await e.draw(v, detail)) ? e.out.canvas.transferToImageBitmap() : null;
  },
  free({ who }) { by.get(who)?.free(); if (who) by.delete(who); },
};

self.onmessage = async ({ data: m }) => {
  try {
    const out = await work[m.op](m);
    self.postMessage({ id: m.id, out }, out instanceof ImageBitmap ? [out] : []);
  } catch (e) {
    self.postMessage({ id: m.id, error: String(e?.message || e) });
  } finally {
    m.small?.close();
    m.big?.close();
  }
};
