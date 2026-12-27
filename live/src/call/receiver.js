// Anamnesis, (c) 2026 the Anamnesis team. See LICENSE.
// The other person's half of a call, rebuilt here from what they sent: nothing but bytes comes in.

import { SemanticDecoder } from '../codec/decoder.js';
import { AVATAR, POSE_OFFSET } from '../codec/schema.js';
import { PHOTO, KEYPOINTS, GLOBAL_CHANNELS } from '../codec/photoProfile.js';
import { FACE, faceBox } from '../codec/faceProfile.js';
import { Carry, Pace } from '../render/carry.js';
import { PhotoModel } from '../codec/photoModel.js';
import { MAX_SAMPLES, quantizeValues } from '../codec/samples.js';
import { decodeLook } from '../capture/faceLook.js';
import { xyOf } from '../capture/frames.js';
import { personMask, cutout, bodyLayer } from '../render/compose.js';
import { T_I_FULL } from '../codec/packet.js';
import { Inbox, unpack, splitMotion, M_PHOTO, M_SAMPLE, M_LOOK } from './wire.js';

const REST_MS = 8000;
const SMOOTH_MS = 2000 / 34; // how far the decoder's spring (stiffness 34) trails behind a steady movement
const LIDS = [160, 159, 158, 387, 386, 385].map((k) => GLOBAL_CHANNELS + 2 * KEYPOINTS.indexOf(k) + 1);

export class Receiver {
  // photo: PhotoRenderer, film: FilmAvatar; reply(message) answers the sender.
  // net: FaceNet and face: its canvas, for the realistic face where the device can draw it.
  constructor({ tracker, photo, film, reply, net = null, face = null, delay = null }) {
    Object.assign(this, { tracker, photo, film, reply, net, face, delay });
    this.pace = new Pace();
    this.facing = null; // the photo whose drawn face is on the canvas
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
    this.shows = null; // the profile now playing
    net?.load().then((ok) => { if (!ok) return this.noFace(); this.queue = this.queue.then(() => this.offerFace()).catch((e) => console.warn('realistic face', e)); });
  }

  // This device will not draw the realistic face: the sender need not wait for it.
  noFace() { this.never = true; if (this.base) this.reply({ plain: 1 }); }

  // Prepares the realistic face for the picture now on the screen, then asks the sender for its numbers.
  async offerFace() {
    const b = this.base;
    if (!this.net?.ready || !b || b.ready || this.closed || this.resting) return;
    await this.net.setPhoto(b.picture, faceBox(b.L3, b.W, b.H));
    if (this.closed || this.base !== b) return;
    b.ready = true;
    this.pace.restart();
    this.reply({ face: b.epoch });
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
    }).finally(() => { this.waiting--; this.swapping = false; });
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
      // Get the realistic face ready before saying that the new picture is here. Otherwise the bent photo flashes up in between.
      const early = this.net?.ready && !this.resting && this.shows === FACE.id;
      if (early) {
        this.swapping = true;
        this.faceReady = await this.net.setPhoto(img, faceBox(L3, W, H)).then(() => true, () => false);
        if (this.closed) return;
      }
      const picture = cutout(img, mask), xy = xyOf(L3), rest = quantizeValues(model.measure(L3));
      const chin = L3[152 * 3 + 1];
      // The head stays close to its place (capture/follow.js), so the photo itself is the best background: no halo.
      const back = Object.assign(document.createElement('canvas'), { width: W, height: H });
      back.getContext('2d').drawImage(img, 0, 0);
      this.photo.setModel(model, back, bodyLayer(img, mask, chin, chin - L3[10 * 3 + 1]));
      this.photo.addSample({ values: rest, field: model.residualField(xy, rest), src: model.sourcePositions(xy), image: picture });
      this.photo.apply(rest);
      this.base = { epoch: m.epoch, model, W, H, L3, samples: 1, picture: img, ready: early && this.faceReady };
      this.swapping = false;
      this.reply({ have: m.epoch });
      if (this.base.ready) return this.reply({ face: m.epoch });
      if (this.never || !this.net) this.reply({ plain: 1 });
      await this.offerFace().catch((e) => console.warn('realistic face', e));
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

  // True if the message was used.
  onMotion(b, now) {
    const m = splitMotion(b);
    if (!m) return false;
    const { packet: p, epoch } = m;
    if (epoch !== 0 && epoch !== this.base?.epoch) return false; // about a picture that is not on the screen
    const id = (p[0] >> 4) & 7;
    if (epoch === 0 ? id !== AVATAR.id : id !== PHOTO.id && !(id === FACE.id && this.base.ready)) return false;
    if (epoch !== this.epoch || id !== this.shows) {
      // A new picture: motion starts again from a full packet, asked for again if it was lost.
      if ((p[0] & 7) !== T_I_FULL) { if (now - (this.asked || 0) > 300) { this.asked = now; this.reply({ resync: 1 }); } return false; }
      this.epoch = epoch;
      this.shows = id;
      this.detail = null;
      this.decoder.profile = null;
      this.decoder.predictor = null;
    }
    this.decoder.onPacket(p, now);
    if (m.detail && this.decoder.lastSeq === p[1]) this.detail = m.detail; // not from a packet that was overtaken
    this.delay?.packet(this.decoder.unwrap.last);
    return true;
  }

  get mode() { return this.epoch === null ? null : this.epoch === 0 ? 'film' : this.shows === FACE.id ? 'face' : 'photo'; }

  frame(now, dt) {
    const v = this.epoch === null ? null : this.decoder.frame(now, dt);
    if (!v) return;
    const newest = this.delay?.newest; // drawing can take a while; later packets are not in this picture
    const shown = () => this.delay?.shown(performance.now(), SMOOTH_MS, newest);
    if (this.epoch === 0) { this.film.resize(); this.film.apply(v); this.film.render(); shown(); }
    else if (this.shows === FACE.id) this.drawFace(v, shown);
    else {
      if (this.base?.epoch === this.epoch) this.photo.apply(v); // else: a new picture is up, its motion is on the way
      this.photo.render();
      shown();
    }
  }

  // The network draws into its own square; the rest of the picture is the key photo. A normal graphics chip gives a few
  // pictures a second. In between, the last head follows the motion numbers, so the picture never stands still.
  async drawFace(v, shown) {
    const b = this.base, now = performance.now();
    if (!b || b.epoch !== this.epoch) return;
    if (this.facing === b) this.compose(b, v);
    if (!b.ready || this.swapping) return;
    // Too slow for some seconds, or hanging: the bent photo takes over. A busy moment passes, so the face gets another chance.
    if (!this.pace.look(now)) return this.rest(b);
    if (this.net.busy) return;
    const drawn = Float32Array.from(v);
    if (!(await this.net.draw(drawn, this.detail).catch((e) => { console.warn('face drawer', e); return false; })) || this.closed || this.base !== b) return;
    b.box ||= faceBox(b.L3, b.W, b.H);
    this.facing = b;
    (this.carry ||= new Carry()).take(this.net.out.canvas, drawn);
    this.compose(b, v);
    this.pace.drew(performance.now());
    this.faces = (this.faces || 0) + 1;
    this.slow = this.slow ? 0.9 * this.slow + 0.1 * this.net.drawMs : this.net.drawMs;
    shown();
  }

  compose(b, v) {
    const c = this.face;
    if (c.width !== b.W || c.height !== b.H) { c.width = b.W; c.height = b.H; }
    const g = c.getContext('2d');
    g.drawImage(b.picture, 0, 0);
    g.drawImage(this.carry.at(v), b.box.x, b.box.y, b.box.side, b.box.side);
  }

  rest(b) {
    b.ready = false;
    this.slow = 0;
    this.resting = true;
    this.reply({ plain: 1 });
    if ((this.rests = (this.rests || 0) + 1) > 3) return;
    setTimeout(() => {
      this.resting = false;
      this.queue = this.queue.then(() => this.offerFace()).catch((e) => console.warn('realistic face', e));
    }, REST_MS);
  }

  close() {
    this.closed = true;
    this.carry?.close();
    this.net?.free();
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
  } else if (profile === FACE) {
    target[0] += 0.7 * Math.sin(s * 1.6);
  } else {
    for (const c of LIDS) target[c] += 0.07 * blink;
    target[5] += 0.012 * Math.sin(s * 1.6);
  }
}
