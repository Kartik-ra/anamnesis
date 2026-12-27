// Anamnesis, (c) 2026 the Anamnesis team. See LICENSE.
// The truth meter: is the face the other person sees really what the camera saw?
// This device keeps a second receiver and feeds it the very bytes that leave for the other side (analysis by
// synthesis). Every few seconds it draws one face from them and holds it against the camera frame they came from.
// The judge is the face tracker, which had no part in drawing: it finds 478 points in both pictures.
// It runs on this device only and uses no online service. It measures the drawing, not who sits at the camera.

import { PhotoRenderer } from '../render/photoRenderer.js';
import { FACE, faceBox } from '../codec/faceProfile.js';
import { compareFaces, matchScore, Recent } from './match.js';
import { Receiver } from './receiver.js';

const EVERY_MS = 4000, SELDOM_MS = 14_000;
const SIDE = 384;

export class TruthMeter {
  // strained(): true while the call needs the whole device; then nothing is checked.
  // result({ score, error, shift, still, camera, drawn }): after every check. score and still are means of the last five;
  // still is what the key photo alone would get, never moving.
  // frozen(): true while the second receiver is held still on purpose, to test the meter.
  constructor({ tracker, net, result, strained = () => false, frozen = () => false }) {
    Object.assign(this, { tracker, result, strained, frozen, last: performance.now(), ours: new Recent(), theirs: new Recent() });
    const canvas = document.createElement('canvas');
    this.photo = new PhotoRenderer(canvas);
    this.photo.renderer.setPixelRatio(1);
    for (const [k, side] of [['clientWidth', 'width'], ['clientHeight', 'height']]) Object.defineProperty(canvas, k, { get: () => this.photo.model?.[side] });
    this.net = net?.twin() || null;
    this.mirror = new Receiver({ tracker, photo: this.photo, film: { setLook() {}, clear() {} }, net: this.net, reply() {} });
  }

  due(now) { return !this.shot && !this.busy && !this.closed && now - this.last > (this.every || EVERY_MS) && !this.strained(); }

  // The camera frame that the next motion packet describes.
  offer(frame) { this.shot = { frame, at: performance.now() }; }

  // The sender has dealt with that frame. packet: the bytes that carry it; null: nothing had to be sent; false: lost.
  sent(packet) {
    if (!this.shot) return;
    if (packet) this.shot.packet = packet;
    else this.check();
  }

  // Everything that leaves this device.
  left(p, now) {
    if (this.closed) return;
    if (p.motion) {
      this.kind = (p.motion[1] >> 4) & 7;
      if (!this.frozen()) this.mirror.onMotion(p.motion, now);
    }
    else this.mirror.onPicture(p.picture);
    if (this.shot?.packet && this.shot.packet === p.motion) this.check();
    else if (this.shot && now - this.shot.at > 1000) this.shot = null;
  }

  drop() { this.shot = null; }

  async check() {
    const { frame } = this.shot, m = this.mirror, b = m.base, d = m.decoder;
    this.shot = null;
    // Not while the second receiver is behind: it would hold old motion against a new picture.
    if (!b || m.epoch !== b.epoch || m.shows !== this.kind || !d.started) return;
    this.busy = true;
    this.last = performance.now();
    try {
      const v = d.predictor.predictAll(d.anchor.ts, new Float32Array(d.profile.N));
      const box = faceBox(b.L3, b.W, b.H), drawn = document.createElement('canvas');
      drawn.width = b.W;
      drawn.height = b.H;
      const g = drawn.getContext('2d');
      if (d.profile === FACE) {
        if (!(await this.net.draw(v, m.detail))) return;
        g.drawImage(b.picture, 0, 0);
        g.drawImage(this.net.out.canvas, box.x, box.y, box.side, box.side);
      } else {
        this.photo.apply(v, Infinity); // no crossfade: the picture as it settles
        this.photo.render();
        g.drawImage(this.photo.canvas, 0, 0, b.W, b.H);
      }
      const cut = (c) => {
        const o = document.createElement('canvas');
        o.width = o.height = SIDE;
        o.getContext('2d').drawImage(c, box.x, box.y, box.side, box.side, 0, 0, SIDE, SIDE);
        return o;
      };
      const camera = cut(frame), mine = cut(drawn);
      const A = await this.tracker.still(camera), B = A && (await this.tracker.still(mine));
      if (!A || this.closed) return; // no face in the camera: nothing to compare with
      if (this.keyOf !== b) {
        this.key = await this.tracker.still(cut(b.picture));
        this.keyOf = b;
      }
      if (this.closed) return;
      const m1 = B ? compareFaces(A, B) : { error: Infinity, shift: 0 }; // no face in the drawing: no match at all
      const still = this.key ? this.theirs.add(matchScore(compareFaces(A, this.key).error)) : null;
      this.result({ score: this.ours.add(matchScore(m1.error)), ...m1, sure: this.ours.sure, still, camera, drawn: mine });
    } catch (e) {
      console.warn('truth meter', e);
    } finally {
      this.busy = false;
      this.every = Math.min(SELDOM_MS, Math.max(EVERY_MS, 12 * (performance.now() - this.last))); // seldom on a slow device
    }
  }

  close() {
    this.closed = true;
    this.mirror.close();
    this.photo.renderer.dispose();
    this.photo.renderer.forceContextLoss(); // browsers allow only a few of these at a time
  }
}
