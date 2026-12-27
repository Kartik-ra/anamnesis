// Anamnesis, (c) 2026 the Anamnesis team. See LICENSE.
// This device's half of a call: camera frames in, a key photo and motion packets out.

import { SemanticEncoder } from '../codec/encoder.js';
import { AVATAR, BLENDSHAPES, POSE_OFFSET } from '../codec/schema.js';
import { PHOTO, STABLE } from '../codec/photoProfile.js';
import { FACE, faceBox } from '../codec/faceProfile.js';
import { T_I_FULL } from '../codec/packet.js';
import { PhotoModel } from '../codec/photoModel.js';
import { MAX_SAMPLES, ADD_DISTANCE, nearestSample, quantizeValues } from '../codec/samples.js';
import { avatarValues } from '../capture/face.js';
import { measureLook, encodeLook } from '../capture/faceLook.js';
import { toFrame, xyOf, jpeg, patchBox } from '../capture/frames.js';
import { follow, followedBox, steadied } from '../capture/follow.js';
import { personMask, blurBackground } from '../render/compose.js';
import { loadToonNet, stylize } from '../render/toonNet.js';
import { Outbox, packPhoto, packSample, packLook, roundPoints } from './wire.js';

const JAW = BLENDSHAPES.indexOf('jawOpen'), LIDS = ['eyeBlinkLeft', 'eyeBlinkRight'].map((n) => BLENDSHAPES.indexOf(n));
const REFRESH_MS = 12_000; // on a strong link a better key photo may follow this soon
const TURNED = 0.32; // radians from the photo
const SEND_HZ = 12;
const DETAIL_MS = 200; // a detail code of this age is still nearly as good as a new one (measured), so the network rests in between
const STAND_IN_MS = 1500; // no picture there by then: a drawn character appears first

export class Sender {
  // link: SimulatedLink, used as the brake on what leaves this device. net: FaceNet, for the realistic face.
  // truth: TruthMeter, gets now and then a camera frame together with the packet made from it.
  constructor({ tracker, link, note, net = null, truth = null }) {
    Object.assign(this, { tracker, link, note, net, truth });
    this.snap = document.createElement('canvas'); // the exact frame the tracker last analysed
    this.outbox = new Outbox(link);
    this.encoder = new SemanticEncoder({ profile: PHOTO });
    this.t0 = performance.now();
    this.show = 'photo'; // photo | toon | cartoon
    this.blur = false;
    this.roomy = false; // the link is strong: pictures cost nothing now, and a good one pays off when it gets weak
    this.noFace = false; // the receiver cannot draw the realistic face at the moment
    this.epoch = 0;
    this.reset();
  }

  reset() {
    this.active = null; // the picture the receiver has confirmed: { epoch, model, W, H, sent }
    this.next = null; // the picture on its way
    this.busy = false;
    this.lookSent = false;
    this.lookBusy = false;
    this.standIn = false; // a drawn character moves until the picture has arrived
    this.values = null;
    this.prevL = null;
    this.still = 0;
    this.farSince = this.turnedSince = 0;
    this.lastPhoto = -1e9;
    this.wantAt = performance.now() + 500;
    this.since = performance.now();
    this.run = (this.run || 0) + 1; // answers from work started before a reset are thrown away
    this.outbox.abort();
    this.truth?.drop();
  }

  setShow(show) {
    this.show = show;
    this.reset();
    this.encoder.setProfile(show === 'cartoon' ? AVATAR : PHOTO);
  }

  // Everything a weak link needs is on the other side, so the drawn face can take over without a drop in quality.
  get armed() {
    if (this.show === 'cartoon') return this.lookSent;
    return !!this.active && (this.show !== 'photo' || !!this.active.box || this.noFace || !this.net || !!this.net.failed);
  }

  // The receiver can draw the realistic face of this picture: send the 69 numbers it needs instead.
  realistic(epoch) {
    if (this.active?.epoch !== epoch || this.active.box || this.show !== 'photo' || !this.net?.canRead) return;
    this.noFace = false;
    this.active.box = faceBox(this.active.L3, this.active.W, this.active.H);
    this.values = null;
    this.encoder.setProfile(FACE);
    this.detail = this.lastDetail = null;
    this.net.setOwn(this.active.frame, this.active.box).catch((e) => console.warn('detail', e));
  }

  // The receiver could not keep up after all: back to the bent photo.
  plain() {
    this.noFace = true;
    if (!this.active?.box) return;
    this.active.box = null;
    this.values = null;
    this.encoder.setProfile(PHOTO);
  }

  // The receiver says the picture is on its screen: motion may now refer to it.
  confirmed(epoch) {
    if (this.next?.epoch !== epoch) return;
    this.active = this.next;
    this.next = null;
    this.standIn = false;
    this.values = null; // measured on the old picture
    this.encoder.setProfile(PHOTO); // the next packet is a full one
  }

  // The receiver could not use the picture: take another.
  refused(epoch) {
    if (this.next?.epoch !== epoch) return;
    this.next = null;
    this.wantAt = performance.now() + 500;
  }

  // Motion packets that never arrived: send those channels again, as they are now.
  lost(seqs) { this.encoder.lost(seqs); }

  resync() { this.encoder.forceI = true; }

  // The call goes on over a new connection: what was on its way is lost.
  rejoin() {
    this.outbox.abort();
    if (this.next) { this.next = null; this.wantAt = performance.now(); }
    if (this.show === 'cartoon' || !this.active) this.lookSent = false;
    this.resync();
  }

  onTrack(r) {
    if (!r.found) { this.still = 0; return; }
    const L = r.landmarks;
    let move = 99;
    if (this.prevL) {
      move = 0;
      const d = STABLE.map((i) => [(L[i * 3] - this.prevL[i * 3]) * r.width, (L[i * 3 + 1] - this.prevL[i * 3 + 1]) * r.height]);
      const mx = d.reduce((n, x) => n + x[0], 0) / d.length, my = d.reduce((n, x) => n + x[1], 0) / d.length;
      // A hand-held phone moves all points alike. That blurs a picture only when it is fast.
      const shake = Math.hypot(mx, my);
      for (const [x, y] of d) move += Math.hypot(x - mx, y - my) / d.length;
      if (shake > 6) move += shake;
    }
    this.prevL = L;
    this.still = move < 1.2 ? this.still + 1 : 0;
    const a = avatarValues(r), now = performance.now(), waited = now - this.wantAt, eyes = Math.max(a[LIDS[0]], a[LIDS[1]]) < 0.5;
    // Best: still, facing the camera, mouth closed. After 3 s a looser frame will do, after 6 s any face.
    const lim = waited > 3000 ? 0.35 : 0.2;
    const good = waited > 6000 || (waited > 0 && eyes && Math.abs(a[POSE_OFFSET]) < lim && Math.abs(a[POSE_OFFSET + 1]) < lim &&
      a[JAW] < (waited > 3000 ? 0.3 : 0.15) && this.still >= (waited > 3000 ? 2 : 6));
    if (this.show === 'cartoon') {
      this.values = a;
      if (!this.lookSent && !this.lookBusy && good && r.snapshot) this.takeLook(r);
      return;
    }
    if (!this.active && !this.next && !this.busy && good && r.snapshot) this.takePhoto(r, waited > 3000);
    const id = this.active, mesh = id && id.model.measure(toFrame(L, id.W, id.H));
    if (id) id.at = follow(id.at || [0, 0, 0], mesh, !id.box);
    if (id?.box) this.readFace(r, id);
    else if (id) this.see(steadied(mesh, id.at), undefined, this.proof(r, id));
    else this.see(this.standIn ? a : null);
    if (!id) {
      // Not while ordinary video is on the screen: nobody would see it.
      if (this.roomy) this.since = now;
      else if (!this.lookSent && !this.lookBusy && r.snapshot && now - this.since > STAND_IN_MS) this.takeLook(r);
      return;
    }
    if (r.snapshot && move < 1.5 && this.show === 'photo' && !id.box) this.learn(r, id, mesh);
    // A bent photo looks wrong far from where it was taken: take a new one at the next calm moment.
    // Its place in the picture does not matter, as the square goes along with the face.
    const v = mesh, far = Math.abs(v[3]) > 0.35;
    // Somebody who stays turned away from the photo gets one from that side, if the link can carry it.
    const turned = Math.max(Math.abs(v[4]), Math.abs(v[5])) > TURNED;
    if (!turned) this.turnedSince = 0;
    else if (!this.turnedSince) this.turnedSince = now;
    else if (now - this.turnedSince > 2500 && now - this.lastPhoto > 8000 && (this.roomy || this.link.capacityBps >= 30_000) && eyes && a[JAW] < 0.3 &&
      this.still >= 3 && !this.next && !this.busy && r.snapshot) return void this.takePhoto(r, true);
    // While the link is strong, replace a hurried photo, or one the caller has moved away from, by a good one.
    const old = id.poor || Math.abs(v[0]) > 0.22 || Math.abs(v[1]) > 0.2 || Math.abs(v[3]) > 0.1;
    if (this.roomy && old && eyes && r.snapshot && now - this.lastPhoto > REFRESH_MS && this.still >= 6 && a[JAW] < 0.15 && !this.next && !this.busy &&
      Math.abs(a[POSE_OFFSET]) < 0.2 && Math.abs(a[POSE_OFFSET + 1]) < 0.2) return void this.takePhoto(r);
    if (!far) this.farSince = 0;
    else if (!this.farSince) this.farSince = now;
    else if (now - this.farSince > 1500 && now - this.lastPhoto > 8000 && this.still >= 4 && a[JAW] < 0.2 && !this.next && !this.busy &&
      Math.abs(a[POSE_OFFSET]) < 0.25 && Math.abs(a[POSE_OFFSET + 1]) < 0.25 && r.snapshot) this.takePhoto(r);
  }

  // New values for the encoder, and when their camera frame was taken.
  see(values, taken = this.tracker.taken, proof = null) {
    this.values = values;
    this.taken = taken;
    if (proof) this.truth.offer(proof);
  }

  // A copy of this camera frame, when the truth meter wants one.
  proof(r, id) {
    const wanted = this.show === 'photo' && r.snapshot && r.width === id.W && r.height === id.H && this.truth?.due(performance.now());
    if (!wanted) return null;
    // The camera frame, moved like the motion numbers: the meter judges the face, not the hand that holds the phone.
    const c = document.createElement('canvas'), g = c.getContext('2d'), box = faceBox(id.L3, id.W, id.H), b = this.square(id, box), k = box.side / b.side;
    c.width = id.W;
    c.height = id.H;
    g.setTransform(k, 0, 0, k, box.x - b.x * k, box.y - b.y * k);
    g.drawImage(this.snap, 0, 0);
    return c;
  }

  // The square around the face as it is now.
  square(id, box = id.box) { return followedBox(box, id.at || [0, 0, 0], id.model.mu, id.model.iod); }

  async readFace(r, id) {
    if (this.reading || !r.snapshot) return;
    this.reading = true;
    const taken = this.tracker.taken, proof = this.proof(r, id), now = performance.now();
    const box = this.square(id);
    const picture = this.net.canDetail && now - (this.detailAt || 0) > DETAIL_MS ? this.net.look(this.snap, box) : null;
    try {
      const { v } = await this.net.read(this.snap, box);
      if (this.active === id) this.see(v, taken, proof);
      // Motion never waits for the detail code: it leaves with the next packet.
      if (picture) {
        this.detailAt = now;
        const code = await this.net.detail(picture, v);
        if (this.active === id && id.box) this.detail = code;
      }
    } catch (e) {
      console.warn('face reader', e);
    } finally {
      this.reading = false;
    }
  }

  frame(W, H) {
    const c = document.createElement('canvas');
    c.width = W;
    c.height = H;
    c.getContext('2d').drawImage(this.snap, 0, 0);
    return c;
  }

  // Everything behind the person is blurred before a picture is made from this frame.
  async blurRoom(frame, L) {
    const W = frame.width, H = frame.height, m = personMask(await this.tracker.segment(frame), L[3] / W, L[4] / H);
    const copy = document.createElement('canvas');
    copy.width = W;
    copy.height = H;
    copy.getContext('2d').drawImage(frame, 0, 0);
    blurBackground(copy, m, frame.getContext('2d'), W, H, Math.round(W / 40));
  }

  // poor: taken in a hurry, with an open mouth or a turned head.
  async takePhoto(r, poor = false) {
    this.busy = true;
    const run = this.run, W = r.width, H = r.height, show = this.show;
    const frame = this.frame(W, H);
    try {
      const L3 = roundPoints(toFrame(r.landmarks, W, H));
      if (this.blur) await this.blurRoom(frame, L3);
      if (show === 'toon') {
        this.note('Painting your cartoon on this device…');
        // Without the cartoon network the call falls back to the drawn character, never to the real face.
        if (!(await loadToonNet())) { if (run === this.run) this.onNoToon(); return; }
        frame.getContext('2d').drawImage(await stylize(frame, W, H), 0, 0);
      }
      const bytes = new Uint8Array(await (await jpeg(frame, this.quality || (this.roomy ? 0.92 : 0.8))).arrayBuffer());
      if (run !== this.run) return;
      const model = new PhotoModel(L3, W, H), epoch = (this.epoch = (this.epoch % 255) + 1);
      this.outbox.cancelWaiting(); // samples of the old picture
      const msg = packPhoto({ epoch, W, H, L3, jpeg: bytes });
      this.next = { epoch, model, W, H, L3, frame, poor, sent: [{ values: quantizeValues(model.measure(L3)) }], far: 0, lastAdd: performance.now() };
      this.lastPhoto = performance.now();
      this.farSince = 0;
      this.outbox.push(msg);
      this.note(`${show === 'toon' ? 'Cartoon' : 'Key photo'} sent once: ${(msg.length / 1024).toFixed(1)} kB. After that, only motion.`);
    } catch (e) {
      console.warn('key photo', e);
      this.wantAt = performance.now() + 1000;
    } finally {
      if (run === this.run) this.busy = false;
    }
  }

  // Which character looks like the caller: 14 bytes, measured on this device.
  async takeLook(r) {
    this.lookBusy = true;
    const run = this.run, W = r.width, H = r.height, frame = this.frame(W, H);
    try {
      const L3 = toFrame(r.landmarks, W, H);
      const look = await measureLook(frame, L3, personMask(await this.tracker.segment(frame), L3[3] / W, L3[4] / H));
      if (run !== this.run) return;
      if (this.active) return; // the picture was faster
      this.outbox.quick = packLook(encodeLook(look));
      this.lookSent = true;
      if (this.show === 'cartoon') this.note('Your look was sent once: 15 bytes. No picture of you leaves this device.');
      else {
        this.standIn = true;
        this.encoder.setProfile(AVATAR);
        this.note('A drawn character stands in for you until your picture has arrived.');
      }
    } catch (e) {
      console.warn('look', e);
      this.wantAt = performance.now() + 1000;
    } finally {
      if (run === this.run) this.lookBusy = false;
    }
  }

  // Send a real face sample when an expression is new and held for a moment.
  async learn(r, id, values) {
    if (id.sent.length >= MAX_SAMPLES || this.outbox.pending || this.next) return;
    const now = performance.now(), q = quantizeValues(values);
    id.far = nearestSample(id.sent, q).dist > ADD_DISTANCE ? id.far + 1 : 0;
    if (id.far < 3 || now - id.lastAdd < 1200) return;
    id.far = 0;
    id.lastAdd = now;
    const L3 = toFrame(r.landmarks, id.W, id.H), xy = xyOf(L3), b = patchBox(id.model, xy, id.W, id.H);
    if (b.w < 16 || b.h < 16) return;
    const run = this.run, frame = this.frame(id.W, id.H);
    id.sent.push({ values: q });
    try {
      if (this.blur) await this.blurRoom(frame, L3);
    } catch { return; } // never send the room when it should be blurred
    if (run !== this.run) return;
    const patch = document.createElement('canvas');
    patch.width = b.w;
    patch.height = b.h;
    patch.getContext('2d').drawImage(frame, b.x, b.y, b.w, b.h, 0, 0, b.w, b.h);
    const bytes = new Uint8Array(await (await jpeg(patch, 0.75)).arrayBuffer());
    if (run === this.run && this.active === id) this.outbox.push(packSample({ epoch: id.epoch, x: b.x, y: b.y, values: q, xy, jpeg: bytes }));
  }

  // Called about every 16 ms.
  tick(now, video) {
    if (video.readyState >= 2 && !this.tracker.busy && video.currentTime !== this.lastTime) {
      this.lastTime = video.currentTime;
      this.tracker.taken = now;
      this.tracker.offer(video, now, this.snap);
    }
    if (this.values && now - (this.lastSend || 0) >= 1000 / SEND_HZ) {
      this.lastSend = now;
      const p = this.encoder.step(this.values, Math.round(now - this.t0));
      this.age = 0.9 * (this.age ?? now - this.taken) + 0.1 * (now - this.taken); // camera frame to packet
      if (p) {
        // The two bytes leave when they are new, and with every full packet in case they were lost.
        const d = this.encoder.profile === FACE && (this.detail || ((p[0] & 7) === T_I_FULL && this.lastDetail)) || null;
        const b = new Uint8Array(1 + p.length + (d?.length || 0));
        if (d) { b.set(d, 1 + p.length); this.lastDetail = d; this.detail = null; }
        b[0] = this.encoder.profile === AVATAR ? 0 : this.active.epoch;
        b.set(p, 1);
        this.motionBytes = (this.motionBytes || 0) + b.length;
        const left = this.link.send({ motion: b }, b.length, now);
        this.truth?.sent(left && b);
      } else this.truth?.sent(null);
    }
    if (now - (this.lastRate || 0) > 500) {
      const s = (now - (this.lastRate || now - 500)) / 1000;
      this.lastRate = now;
      this.encoder.controlRate(((this.motionBytes || 0) * 8) / s, Math.max(800, Math.min(3000, 0.7 * this.link.capacityBps)), this.link.queueDelay(now));
      this.motionBytes = 0;
    }
    this.outbox.pump(now);
  }
}
