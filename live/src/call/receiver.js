// Anamnesis, (c) 2026 Team Sacred_coders. See LICENSE.
// The other person's half of a call, rebuilt here from what they sent: nothing but bytes comes in.

import { SemanticDecoder } from '../codec/decoder.js';
import { AVATAR, POSE_OFFSET } from '../codec/schema.js';
import { PHOTO, KEYPOINTS, GLOBAL_CHANNELS } from '../codec/photoProfile.js';
import { PhotoModel } from '../codec/photoModel.js';
import { MAX_SAMPLES, quantizeValues } from '../codec/samples.js';
import { decodeLook } from '../capture/faceLook.js';
import { xyOf } from '../capture/frames.js';
import { personMask, cutout, cleanPlate, bodyLayer } from '../render/compose.js';
import { T_I_FULL } from '../codec/packet.js';
import { Inbox, unpack, motionOk, M_PHOTO, M_SAMPLE, M_LOOK } from './wire.js';

const LIDS = [160, 159, 158, 387, 386, 385].map((k) => GLOBAL_CHANNELS + 2 * KEYPOINTS.indexOf(k) + 1);

export class Receiver {
  // photo: PhotoRenderer, film: FilmAvatar; reply(message) answers the sender.
  constructor({ tracker, photo, film, reply }) {
    Object.assign(this, { tracker, photo, film, reply });
    this.inbox = new Inbox();
    this.decoder = new SemanticDecoder();
    this.decoder.idle = idle;
    this.decoder.onLost = (seqs) => reply({ lost: seqs });
    this.base = null; // { epoch, model, W, H, picture }
    this.epoch = null; // epoch of the motion now playing (0 = drawn character)
    this.queue = Promise.resolve();
    this.waiting = 0;
    this.pictures = 0;
    this.closed = false;
  }

  onPicture(chunk) {
    const b = this.inbox.add(chunk);
    const m = b && unpack(b);
    if (!m) return;
    if (this.waiting >= 4) { // arriving faster than they can be opened
      if (m.type === M_PHOTO) this.reply({ refused: m.epoch });
      return;
    }
    this.pictures++;
    this.waiting++;
    // One at a time: a face sample needs its key photo in place first.
    this.queue = this.queue.then(() => !this.closed && this.install(m)).catch((e) => {
      console.warn('picture refused', e);
      if (m.type === M_PHOTO) this.reply({ refused: m.epoch });
    }).finally(() => { this.waiting--; });
  }

  async install(m) {
    if (m.type === M_LOOK) return this.film.setLook(decodeLook(m.look));
    const base = this.base;
    if (m.type === M_SAMPLE && (base?.epoch !== m.epoch || base.samples >= MAX_SAMPLES || m.x + m.w > base.W || m.y + m.h > base.H)) return;
    const img = await createImageBitmap(new Blob([m.jpeg], { type: 'image/jpeg' }));
    if (m.type === M_PHOTO) {
      const { W, H, L3 } = m;
      if (img.width !== W || img.height !== H) throw new Error('wrong picture size');
      const model = new PhotoModel(L3, W, H);
      const mask = personMask(await this.tracker.segment(img), L3[3] / W, L3[4] / H);
      if (this.closed) return;
      const picture = cutout(img, mask), xy = xyOf(L3), rest = quantizeValues(model.measure(L3));
      const chin = L3[152 * 3 + 1];
      this.photo.setModel(model, cleanPlate(img, mask), bodyLayer(img, mask, chin, chin - L3[10 * 3 + 1]));
      this.photo.addSample({ values: rest, field: model.residualField(xy, rest), src: model.sourcePositions(xy), image: picture });
      this.photo.apply(rest);
      this.base = { epoch: m.epoch, model, W, H, samples: 1 };
      this.reply({ have: m.epoch });
      return;
    }
    if (m.type === M_SAMPLE && this.base?.epoch === m.epoch) {
      const { model, W, H } = this.base;
      const mask = personMask(await this.tracker.segment(img), (m.xy[2] - m.x) / img.width, (m.xy[3] - m.y) / img.height);
      if (this.closed || this.base?.epoch !== m.epoch) return;
      this.base.samples++;
      const feather = document.createElement('canvas');
      feather.width = img.width;
      feather.height = img.height;
      const g = feather.getContext('2d');
      g.filter = 'blur(6px)';
      g.fillRect(10, 10, img.width - 20, img.height - 20);
      const c = document.createElement('canvas');
      c.width = W;
      c.height = H;
      c.getContext('2d').drawImage(cutout(img, mask, feather), m.x, m.y);
      this.photo.addSample({ values: m.values, field: model.residualField(m.xy, m.values), src: model.sourcePositions(m.xy), image: c });
    }
  }

  onMotion(b, now) {
    const p = b.subarray(1), epoch = b[0];
    if (!motionOk(p)) return;
    if (epoch !== 0 && epoch !== this.base?.epoch) return; // about a picture that is not on the screen
    if (((p[0] >> 4) & 7) !== (epoch === 0 ? AVATAR.id : PHOTO.id)) return;
    if (epoch !== this.epoch) {
      // A new picture: motion starts again from a full packet, asked for again if it was lost.
      if ((p[0] & 7) !== T_I_FULL) { if (now - (this.asked || 0) > 300) { this.asked = now; this.reply({ resync: 1 }); } return; }
      this.epoch = epoch;
      this.decoder.profile = null;
      this.decoder.predictor = null;
    }
    this.decoder.onPacket(p, now);
  }

  get mode() { return this.epoch === null ? null : this.epoch === 0 ? 'film' : 'photo'; }

  frame(now, dt) {
    const v = this.epoch === null ? null : this.decoder.frame(now, dt);
    if (!v) return;
    if (this.epoch === 0) { this.film.resize(); this.film.apply(v); this.film.render(); }
    else {
      if (this.base?.epoch === this.epoch) this.photo.apply(v); // else: a new picture is up, its motion is on the way
      this.photo.render();
    }
  }

  close() {
    this.closed = true;
    this.photo.clear();
    this.photo.render();
    this.film.clear();
  }
}

// While nothing arrives the face stays alive: it breathes and blinks.
function idle(profile, target, ms) {
  const s = ms / 1000, phase = s % 3.7, blink = phase < 0.15 ? Math.sin((phase / 0.15) * Math.PI) : 0;
  if (profile === AVATAR) {
    target[8] = Math.max(target[8], blink);
    target[9] = Math.max(target[9], blink);
    target[POSE_OFFSET] += 0.015 * Math.sin(s * 1.6);
  } else {
    for (const c of LIDS) target[c] += 0.07 * blink;
    target[5] += 0.012 * Math.sin(s * 1.6);
  }
}
