// Anamnesis, (c) 2026 the Anamnesis team. See LICENSE.
// The two-device call page: connects the camera, the sender, the connection and the receiver.

import { asset } from '../base.js';
import { FaceTracker } from '../capture/face.js';
import { SimulatedLink } from '../net/channel.js';
import { PixelCall } from '../net/pixelcall.js';
import { PhotoRenderer } from '../render/photoRenderer.js';
import { FilmAvatar } from '../render/film.js';
import { FaceNet, TOO_SLOW_MS, faceNetState } from '../render/faceNet.js';
import { Peer } from './peer.js';
import { Sender } from './sender.js';
import { Receiver } from './receiver.js';
import { unpackInvite } from './invite.js';
import { DelayMeter } from './delay.js';
import { Faults, FAULTS } from './faults.js';
import { TruthMeter } from './truth.js';
import { Graph } from './graph.js';
import { readControl, videoOk, Inbox } from './wire.js';
import { SlideShare, unpackSlide, arrived } from './slides.js';
import { Relay } from './relay.js';
import { Meeting, newSecret, secretOf } from './meeting.js';
import { drawQr } from '../message/qr.js';

const $ = (id) => document.getElementById(id);
// The internet lever, from strong to almost gone: bits per second, share of packets lost.
const PATIENCE_MS = 9000; // for a direct connection
const RELAY_BPS = 100_000;
const BLOCKED = 'The two devices could not reach each other. Put both on the same Wi-Fi or phone hotspot, then start again.';
const LIMITS = [[2_000_000, 0], [100_000, 0], [30_000, 0.05], [8000, 0.2], [5000, 0.35]];
const SAYS = ['Strong', 'Fair: 100 kb/s', 'Weak: 30 kb/s, 5 % lost', 'Very weak: 8 kb/s, 20 % lost', 'Almost gone: 5 kb/s, 35 % lost'];
const FRESH_MS = 1200; // ordinary video older than this gives way to the drawn face
const STARVED = 7; // half-seconds in a row without any video before the internet is called weak: a busy device pauses for less
const HOLD_MS = 25_000; // the lever waits this long at most for the first photo
const REST_MS = 15_000; // how long ordinary video rests after the real internet could not carry it
const fmt = (b) => (b >= 1e6 ? (b / 1e6).toFixed(2) + ' Mb/s' : b >= 1e4 ? Math.round(b / 1e3) + ' kb/s' : (b / 1e3).toFixed(1) + ' kb/s');

const tracker = new FaceTracker((r) => call?.sender.onTrack(r));
const photo = new PhotoRenderer($('photoCanvas'));
photo.whole = true;
const film = new FilmAvatar($('filmCanvas'));
const net = new FaceNet({ wantDetail: new URLSearchParams(location.search).has('detail') });
const graph = new Graph($('graph'), $('graphNow'));
const draws = !new URLSearchParams(location.search).has('mesh'); // call.html?mesh: always the bent photo
let trackerReady = null;
let call = null; // everything that belongs to one call
let picture = null; // { video, stop() }
let meeting = null; // open until the two devices have found each other

const fail = (e) => { console.error(e); $('err').textContent = e.message || String(e); };
const step = (id) => { for (const s of ['step1', 'stepMeet', 'stepInvite', 'stepJoin']) $(s).hidden = s !== id; $('err').textContent = ''; };

// ---- this device's picture ------------------------------------------------------------------
async function openPicture(kind) {
  const video = $('self');
  if (kind === 'camera') {
    if (!navigator.mediaDevices?.getUserMedia) throw new Error(window.isSecureContext ? 'The browser inside this app cannot use the camera. Open the link in Chrome or Safari.' : 'The camera needs a secure page: open it as http://localhost or https.');
    let stream;
    try {
      stream = await navigator.mediaDevices.getUserMedia({ video: { width: 640, height: 480, frameRate: 30, facingMode: 'user' }, audio: false });
    } catch (e) {
      throw new Error(e.name === 'NotAllowedError' ? 'Camera access was refused. Allow it in the address bar, or choose a test clip.' : 'No camera could be opened. Close other apps that use it, or choose a test clip.');
    }
    const opened = { video, stop() { stream.getTracks().forEach((t) => t.stop()); video.srcObject = null; } };
    video.srcObject = stream;
    try { await video.play(); } catch (e) { opened.stop(); throw e; }
    return opened;
  }
  video.src = asset('test/') + kind;
  video.loop = true;
  await video.play();
  // The tracker sees the clip at webcam size.
  const c = document.createElement('canvas');
  c.width = 640;
  c.height = Math.round((640 * video.videoHeight) / video.videoWidth / 2) * 2;
  const g = c.getContext('2d');
  Object.defineProperty(c, 'readyState', { get: () => video.readyState });
  Object.defineProperty(c, 'videoWidth', { get: () => 640 });
  Object.defineProperty(c, 'currentTime', { get: () => { g.drawImage(video, 0, 0, c.width, c.height); return video.currentTime; } });
  return { video: c, stop() { video.pause(); video.removeAttribute('src'); video.load(); } };
}

// ---- one call ---------------------------------------------------------------------------------
// Only one at a time, or a second camera stream would be opened and never closed.
let preparing = false;
async function prepare() {
  if (preparing) throw new Error('The camera is still opening. Answer the browser\'s question first.');
  preparing = true;
  try { return await open(); } catch (e) { await endCall(); throw e; } finally { preparing = false; }
}
async function open() {
  await endCall();
  $('err').textContent = 'Opening the camera and the face tracker…';
  picture = await openPicture($('source').value);
  await (trackerReady ||= tracker.init().catch((e) => { trackerReady = null; throw e; }));
  // Load the person cut-out now, while the codes are exchanged, not in the first seconds of the call.
  tracker.segment(Object.assign(document.createElement('canvas'), { width: 64, height: 64 })).catch(() => {});
  $('err').textContent = '';
  const link = new SimulatedLink({ seed: Date.now() & 0xffff }), linkP = new SimulatedLink({ seed: 5 });
  for (const l of [link, linkP]) Object.assign(l, { header: 'payload', latencyMs: 0, jitterMs: 0, maxQueueMs: 300 });
  linkP.maxQueueMs = 800;
  const c = (call = { link, linkP, open: false, inLog: [], pxLog: [], timer: null, mic: null, level: 0, compare: false, direct: false, theyCompare: false, theyDirect: false, late: [], slideIn: new Inbox(), wanted: 0 });
  const tell = (m) => c.peer.send('control', JSON.stringify(m));
  c.tell = tell;
  c.peer = new Peer({ stun: !!meeting || $('stun').checked, on: { state: (s) => onState(c, s), message: (ch, d) => onMessage(c, ch, d), audio: (s) => hear(c, s) } });
  c.delay = new DelayMeter();
  c.faults = new Faults({ take: (b, now) => c.receiver.onMotion(b, now), done: (name, text) => { if (c === call) { $('faultNote').textContent = text; faultButtons(false); } } });
  c.truth = new TruthMeter({ tracker, net, frozen: () => c.faults.frozen, result: (r) => showTruth(c, r), strained: () => c.receiver.mode === 'face' && c.receiver.slow > TOO_SLOW_MS });
  c.sender = new Sender({ tracker, link, net, truth: c.truth, note: (t) => { $('note').textContent = c.direct && !c.restUntil ? 'Your photo is ready: if the internet drops, your face is drawn from it.' : t; } });
  c.sender.blur = $('blur').checked;
  c.sender.onNoToon = () => { $('note').textContent = 'The cartoon network cannot run on this device; showing the 3D character instead.'; setShow('cartoon'); };
  if (!draws) net.load(); // it can still send the numbers
  c.receiver = new Receiver({ tracker, photo, film, net: draws ? net : null, face: $('faceCanvas'), delay: c.delay, reply: tell });
  link.onDeliver = (p) => {
    if (p.slide) return c.peer.send('slide', p.slide);
    c.peer.send(p.motion ? 'motion' : 'picture', p.motion || p.picture);
    c.truth.left(p, performance.now());
  };
  c.slides = new SlideShare({ link, state: (s) => showSharing(c, s) });
  // Ordinary video for comparison: one half encodes here, the other half decodes what they send.
  c.pxOut = new PixelCall(document.createElement('canvas'), linkP);
  if (c.pxOut.supported) c.pxOut.supported = await VideoEncoder.isConfigSupported({ codec: 'vp8', width: 640, height: 480, bitrate: 700_000, framerate: 30 }).then((s) => !!s.supported, () => false);
  linkP.onDeliver = (p) => {
    const b = new Uint8Array(13 + p.data.length), d = new DataView(b.buffer);
    b[0] = p.type === 'key' ? 1 : 0;
    d.setUint32(1, p.seq, true);
    d.setFloat64(5, p.ts, true);
    b.set(p.data, 13);
    c.peer.send('pixels', b);
  };
  c.pxIn = new PixelCall($('pixelCanvas'), new SimulatedLink());
  c.pxIn.requestKey = () => { const now = performance.now(); if (now - (c.askedKey || 0) > 400) { c.askedKey = now; tell({ key: 1 }); } };
  return c;
}

// The bent photo is fitted to the page only while it is on the screen.
function refit() { if (call) call.refit = true; }

function hear(c, stream) { c.audio = new Audio(); c.audio.srcObject = stream; c.audio.play().catch(() => {}); }

function onState(c, s) {
  if (c !== call) return;
  if (s === 'open') return begin(c);
  if (s === 'failed') {
    if (c.open) reconnect(c);
    else if (c.secret) goRound(c);
    else leave(new Error(BLOCKED));
  }
}

// No direct connection: the call goes through the encrypted relay instead. The host decides, so that the two
// devices never end up on different ways; the guest keeps listening for a late direct connection until then.
function goRound(c) {
  if (c !== call || c.open || c.relay) return;
  if (c.role === 'host') c.peer.close();
  $('meetState').textContent = 'This network blocks direct calls. Going another way…';
  useRelay(c, () => begin(c), () => leave(new Error(BLOCKED)));
}

function useRelay(c, opened, failed) {
  const relay = (c.relay = new Relay({ secret: c.secret, role: c.role, giveUpMs: 30_000, on: {
    state: (s) => {
      if (c !== call || relay !== c.relay) return;
      if (s === 'open') { c.peer.close(); c.peer = relay; opened(); } else if (c.peer === relay) reconnect(c); else failed();
    },
    message: (ch, d) => { if (relay === c.relay) onMessage(c, ch, d); },
    audio: (s) => hear(c, s),
  } }));
  relay.open().catch(failed);
}

// The connection broke in the middle of a call, for example because a phone left the Wi-Fi. Both devices still have the
// photo, the networks and the secret of the link, so the call goes on through the relay.
function reconnect(c) {
  if (c !== call || c.joining) return;
  const over = () => { if (c === call) finish('The connection was lost.'); };
  if (!c.secret) return over(); // swapped by hand: there is no way to find each other again
  c.joining = true;
  $('lost').hidden = false;
  if (c.peer === c.relay) c.peer = { send: () => false, close() {}, traffic: async () => null, setVoice: async () => {} };
  useRelay(c, () => {
    c.joining = false;
    $('lost').hidden = true;
    c.slideIn = new Inbox();
    c.receiver.inbox = new Inbox();
    c.compare = false;
    showVideo(c, false, false);
    c.sender.rejoin();
    c.slides.again();
    applyLimit(c.level);
    c.tell({ compare: false, direct: false, limit: c.wanted });
    if (c.mic) c.peer.setVoice(c.mic.getAudioTracks()[0]).catch(() => {});
    c.peer.safety().then((s) => { $('safety').textContent = s; }).catch(() => {});
    $('note').textContent = 'Connected again.';
  }, over);
}

function begin(c) {
  if (c.open) return;
  c.open = true;
  clearTimeout(c.patience);
  if (c.peer !== c.relay) c.relay?.close();
  closeMeeting();
  $('err').textContent = '';
  for (const id of ['sOut', 'sIn', 'sWire', 'sRtt', 'sDelay', 'inRate']) $(id).textContent = '–';
  $('truth').hidden = $('theirMatch').hidden = $('inRate').hidden = $('kind').hidden = true;
  graph.clear();
  $('setup').hidden = true;
  $('inCall').hidden = false;
  $('wait').hidden = false;
  $('lost').hidden = true;
  $('safety').textContent = '…';
  c.peer.safety().then((s) => { $('safety').textContent = s; }).catch(() => { $('safety').textContent = 'not available'; });
  $('faultNote').textContent = '';
  faultButtons(false);
  $('note').textContent = 'Look at the camera, mouth closed: taking your first picture…';
  setShow($('show').value);
  applyLimit(0);
  keepAwake(c);
  c.last = performance.now();
  c.t0 = c.last;
  // A worker keeps time, so the call goes on when this window is behind another one.
  c.timer = new Worker(URL.createObjectURL(new Blob(['setInterval(() => postMessage(0), 16)'], { type: 'text/javascript' })));
  c.timer.onmessage = () => tick(c);
  c.stats = setInterval(() => showStats(c), 500);
  requestAnimationFrame(function draw(now) {
    if (c !== call) return;
    const mode = c.receiver.mode;
    if (mode && mode !== c.mode) {
      c.mode = mode;
      $('wait').hidden = true;
      $('kind').hidden = false;
      $('photoCanvas').hidden = mode !== 'photo';
      $('filmCanvas').hidden = mode !== 'film';
      $('faceCanvas').hidden = mode !== 'face';
      refit();
    }
    const t = performance.now();
    // Ordinary video while it is fresh; the drawn face, which is always kept ready, as soon as it is not.
    // Before the first photo there is nothing to draw, so the last video picture stays.
    const direct = c.theyDirect && (c.pxIn.frozenMs(t) < FRESH_MS || (!mode && !!c.showsDirect));
    if (direct !== c.showsDirect) {
      c.showsDirect = direct;
      $('pixelCanvas').classList.toggle('on', direct);
      $('kind').textContent = direct ? 'Ordinary video' : 'Redrawn by AI';
      if (direct) { $('wait').hidden = true; $('kind').hidden = false; }
    }
    showShape(c, direct, mode);
    if (c.refit && !direct && mode === 'photo') { c.refit = false; photo.resize(); }
    if (!direct) c.receiver.frame(t, (t - c.last) / 1000);
    c.last = t;
    requestAnimationFrame(draw);
  });
}

// An upright picture, from a phone, is shown whole instead of cut to a wide one.
function showShape(c, direct, mode) {
  const b = c.receiver.base, p = $('pixelCanvas'), tall = direct ? p.height > p.width : mode !== 'film' && !!b && b.H > b.W;
  if (tall === c.tall) return;
  c.tall = tall;
  $('faceStage').classList.toggle('tall', tall);
  refit();
}

// A phone would turn its screen off in the middle of the call.
async function keepAwake(c) {
  const lock = await navigator.wakeLock?.request('screen').catch(() => null);
  if (c === call) c.awake = lock; else lock?.release();
}
document.addEventListener('visibilitychange', () => { if (call?.open && !document.hidden) keepAwake(call); });
$('self').addEventListener('resize', () => $('self').classList.toggle('tall', $('self').videoHeight > $('self').videoWidth));

function onMessage(c, channel, data) {
  if (c !== call) return;
  const now = performance.now();
  if (channel === 'control') {
    const m = readControl(data);
    if (!m) return;
    if (m.have) c.sender.confirmed(m.have);
    if (m.face) c.sender.realistic(m.face);
    if (m.plain) c.sender.plain();
    // Clock comparison for the delay meter: our question comes back with their clock, set back to their camera frame.
    if (m.ask !== undefined) c.tell({ asked: m.ask, clock: now - c.sender.t0 + (c.sender.age || 0) });
    if (m.asked !== undefined) c.delay.pong(m.asked, m.clock, now);
    if (m.refused) c.sender.refused(m.refused);
    if (m.resync) c.sender.resync();
    if (m.lost) c.sender.lost(m.lost);
    if (m.match !== undefined) { c.theirMatch = [now, m.match]; showTheirMatch(c); }
    if (m.key) c.pxOut.needKey = true;
    if (LIMITS[m.limit]) setLimit(c, m.limit);
    if (m.compare !== undefined || m.direct !== undefined) showVideo(c, !!m.compare, !!m.direct);
    if (m.weak && c.direct) { c.restUntil = now + REST_MS; $('note').textContent = 'The internet got weak, so your drawn face took over.'; updateVideo(c); }
    if (m.slides === false) hideSlide(c);
    if (m.bye) finish('The other person ended the call.');
    return;
  }
  if (typeof data === 'string') return;
  // During a cut nothing gets in. Pictures and slides are sent again by the browser, so they only come later.
  const again = channel === 'picture' || channel === 'slide';
  if (c.faults.blocks(now)) { if (again && c.late.length < 5000) c.late.push([channel, data]); return; }
  if (again && c.late.length) flushLate(c);
  if (channel === 'pixels') {
    if (data.length < 14 || !(c.theyCompare || c.theyDirect) || !videoOk(!!data[0], data.subarray(13))) return;
    c.pxLog.push([now, data.length - 13]);
    const d = new DataView(data.buffer, data.byteOffset);
    c.pxIn.receive({ type: data[0] ? 'key' : 'delta', seq: d.getUint32(1, true), ts: d.getFloat64(5, true), data: data.subarray(13) }, now);
    // The whole picture that was asked for can be lost as well: ask again.
    if (c.pxIn.waitingKey && now - (c.askedKey || 0) > 1500) c.pxIn.requestKey();
    return;
  }
  c.inLog.push([now, data.length]);
  if (channel === 'motion') c.receiver.onMotion(data, now);
  else if (channel === 'picture') c.receiver.onPicture(data);
  else if (channel === 'slide') onSlide(c, data);
}
function flushLate(c) {
  const late = c.late;
  c.late = [];
  for (const [channel, data] of late) onMessage(c, channel, data);
}

function tick(c) {
  if (c !== call) return;
  const now = performance.now();
  if (c.wanted !== c.level && (c.sender.armed || now - c.wantedAt > HOLD_MS)) applyLimit(c.wanted);
  c.sender.roomy = c.direct;
  c.faults.tick(now);
  if (c.late.length && !c.faults.blocks(now)) flushLate(c);
  c.sender.tick(now, picture.video);
  c.slides.tick(now, !c.sender.outbox.pending);
  c.link.pump(now);
  if (c.restUntil && now > c.restUntil) { c.restUntil = 0; updateVideo(c); }
  if (c.compare || c.direct) c.pxOut.tick(now);
  c.linkP.pump(now);
}

// ---- controls ---------------------------------------------------------------------------------
// The first photo costs about 40 kB, once. It must be across before the link is made weak, or the other side would only see
// a stand-in for the next minute. Until then ordinary video goes on, and the page says so.
function setLimit(c, i) {
  if (!c.wanted) c.wantedAt = performance.now();
  c.wanted = i;
  if (!i || c.level || c.sender.armed) applyLimit(i); else updateVideo(c);
}

function applyLimit(i) {
  call.wanted = i;
  const [most, loss] = LIMITS[i], bps = call.peer === call.relay ? Math.min(most, RELAY_BPS) : most;
  for (const l of [call.link, call.linkP]) Object.assign(l, { capacityBps: bps, lossRate: loss, bursty: loss > 0 });
  if (i !== call.level) $('note').textContent = i ? 'Only the face’s motion is sent now: a few hundred bytes a second.' : '';
  call.level = i;
  call.pxOut.setBitrate(Math.min(bps, 700_000)); // an ordinary call uses about this much on a good link
  updateVideo(call);
}

// On a strong link this is an ordinary video call. The key photo and the motion travel all the same, so the drawn
// face is ready at the moment the link gets weak. Never with a blurred room or a drawn character: video would show both.
function updateVideo(c) {
  const drawnOnly = c.sender.blur || c.sender.show !== 'photo';
  const round = c.peer === c.relay, direct = !round && c.level === 0 && !c.compare && !drawnOnly && !c.restUntil && c.pxOut.supported, running = c.direct || c.compare;
  if (direct !== c.direct) {
    c.direct = direct;
    if (direct && !running) c.pxOut.start(picture.video, 700_000);
    if (!direct && !c.compare) stopVideo(c);
    c.tell({ compare: c.compare, direct });
  }
  const waits = c.wanted !== c.level;
  $('limit').value = String(LIMITS.length - 1 - c.wanted);
  $('limitSays').textContent = SAYS[c.wanted];
  $('limitDoes').textContent = waits ? 'starts in a moment: your first photo is still on its way' : round ? 'this network blocks direct video, so the face is drawn from a few numbers' : direct ? 'best quality: ordinary video. Pull the lever down to see what we do on a weak link' : c.level === 0 && c.restUntil ? 'but your real internet is weak: the face is drawn' : c.level === 0 && drawnOnly ? 'you chose not to send video, so you are drawn' : 'the face is drawn from a few numbers';
  $('compareBtn').hidden = round || (c.level === 0 && !c.compare);
  $('compareBtn').textContent = c.compare ? 'Hide ordinary video' : 'Show ordinary video on this link';
  $('compareBtn').setAttribute('aria-pressed', c.compare);
}
function stopVideo(c) {
  c.pxOut.stop();
  Object.assign(c.linkP, { inFlight: [], busyUntil: 0, lastDelivery: 0 }); // camera video still waiting is thrown away
}

async function setShow(v) {
  $('showLive').value = $('show').value = v;
  if (v !== 'photo' && call.compare) await setCompare(false); // ordinary video would show the real face
  call.sender.setShow(v);
  updateVideo(call);
}

async function setCompare(on) {
  const c = call;
  if (on && c.sender.blur) {
    $('note').textContent = 'Ordinary video would show your room. Turn off the blur first to compare.';
    return;
  }
  c.compare = on;
  if (on) {
    if (c.sender.show !== 'photo') setShow('photo');
    if (!c.direct) await c.pxOut.start(picture.video, Math.min(c.link.capacityBps, 700_000));
    c.direct = false;
  } else stopVideo(c);
  c.tell({ compare: on, direct: false });
  updateVideo(c);
}

// Ordinary video from the other side: beside the drawn face, or in its place.
function showVideo(c, beside, direct) {
  const was = c.theyCompare || c.theyDirect;
  if ((beside || direct) && !was) c.pxIn.start(null, 100_000);
  if (!beside && !direct && was) c.pxIn.stop();
  c.theyCompare = beside;
  c.theyDirect = direct && !beside;
  $(beside ? 'pixelStage' : 'faceStage').prepend($('pixelCanvas'));
  $('pixelPanel').hidden = !beside;
  $('screen').classList.toggle('two', beside);
  requestAnimationFrame(refit);
}

// ---- slides -----------------------------------------------------------------------------------
async function onSlide(c, data) {
  const b = c.slideIn.add(data), part = arrived(c.slideIn), s = b && unpackSlide(b);
  $('slideState').textContent = s ? '' : part === null ? '' : `${c.slideSharp === false ? 'getting sharper' : 'slide arriving'}: ${Math.round(part * 100)} %`;
  if (!s || c.opening) return;
  c.opening = true;
  try {
    const img = await createImageBitmap(new Blob([s.image], { type: s.type }));
    if (c !== call || img.width !== s.w || img.height !== s.h) return;
    const v = $('slideCanvas');
    Object.assign(v, { width: s.w, height: s.h });
    v.getContext('2d').drawImage(img, 0, 0);
    c.slideSharp = s.sharp;
    $('slidePanel').hidden = false;
    $('screen').classList.add('slides');
    requestAnimationFrame(refit);
  } catch (e) { console.warn('slide refused', e); } finally { c.opening = false; }
}
function hideSlide(c) {
  c.slideIn = new Inbox();
  c.slideSharp = undefined;
  $('slidePanel').hidden = true;
  $('slideState').textContent = '';
  $('screen').classList.remove('slides');
  requestAnimationFrame(refit);
}
function showSharing(c, s) {
  if (c !== call) return;
  $('slideText').textContent = s.on ? 'Stop sharing' : 'Share a slide';
  $('slideBtn').setAttribute('aria-pressed', s.on);
  $('slideMenu').hidden = true;
  $('slideTurn').hidden = !(s.pages > 1);
  $('slidePage').textContent = s.pages ? `${s.page} of ${s.pages}` : '';
  $('note').textContent = !s.on ? 'You stopped sharing.' : s.bytes ? `Slide sent once: ${(s.bytes / 1024).toFixed(0)} kB. Nothing more until it changes.` : 'Sharing the window. A slide leaves when it stands still.';
  if (!s.on) c.tell({ slides: false });
}
$('slideBtn').addEventListener('click', () => { if (!call) return; if (call.slides.on) call.slides.stop(); else $('slideMenu').hidden = !$('slideMenu').hidden; });
$('slideWindow').hidden = !navigator.mediaDevices?.getDisplayMedia;
$('slideWindow').addEventListener('click', () => call?.slides.window().catch((e) => { $('slideMenu').hidden = true; if (e.name !== 'NotAllowedError') $('note').textContent = 'The window could not be shared: ' + e.message; }));
$('slideFiles').addEventListener('click', () => $('slideInput').click());
$('slideInput').addEventListener('change', async () => {
  const files = [...$('slideInput').files];
  $('slideInput').value = '';
  if (call) await call.slides.open(files).catch((e) => { $('note').textContent = e.message; });
});
$('slideBack').addEventListener('click', () => call?.slides.turn(-1));
$('slideNext').addEventListener('click', () => call?.slides.turn(1));

$('showLive').addEventListener('change', () => call && setShow($('showLive').value));
$('compareBtn').addEventListener('click', () => call && setCompare(!call.compare).catch(fail));
$('limit').addEventListener('input', () => { if (call) { const i = LIMITS.length - 1 - $('limit').value; setLimit(call, i); call.tell({ limit: i }); } });
$('blur').addEventListener('change', async () => { if (call) { call.sender.blur = $('blur').checked; if (call.sender.blur && call.compare) await setCompare(false); if (call && call.sender.show !== 'cartoon') call.sender.setShow(call.sender.show); if (call) updateVideo(call); } });
const faultButtons = (off) => { for (const b of document.querySelectorAll('[data-fault]')) b.disabled = off; };
for (const b of document.querySelectorAll('[data-fault]')) b.addEventListener('click', () => {
  if (!call?.faults.start(b.dataset.fault, performance.now())) return;
  $('faultNote').textContent = FAULTS[b.dataset.fault].says;
  faultButtons(true);
});
$('micBtn').addEventListener('click', async () => {
  const c = call;
  if (!c) return;
  $('micBtn').disabled = true;
  try {
    if (c.mic) {
      c.mic.getTracks().forEach((t) => t.stop());
      c.mic = null;
      await c.peer.setVoice(null);
    } else {
      const mic = await navigator.mediaDevices.getUserMedia({ audio: { echoCancellation: true, noiseSuppression: true } });
      if (c !== call) return mic.getTracks().forEach((t) => t.stop());
      c.mic = mic;
      await c.peer.setVoice(mic.getAudioTracks()[0]);
    }
    showMic(!!c.mic);
  } catch (e) {
    $('note').textContent = 'The microphone could not be opened: ' + (e.message || e);
  } finally {
    $('micBtn').disabled = false;
  }
});
const showMic = (on) => { $('micText').textContent = on ? 'Turn off microphone' : 'Turn on microphone'; $('micBtn').setAttribute('aria-pressed', on); };
const toggle = (button, box) => { $(button).onclick = () => { $(box).hidden = !$(box).hidden; $(button).setAttribute('aria-expanded', !$(box).hidden); }; };
toggle('infoBtn', 'info');
toggle('handBtn', 'hand');
$('endBtn').addEventListener('click', () => { call?.tell({ bye: 1 }); setTimeout(() => finish('Call ended. Camera and microphone are off.'), 100); });
window.addEventListener('pagehide', () => call?.tell?.({ bye: 1 }));
window.addEventListener('resize', refit);
// Load everything while the person reads this page. Preparing the networks keeps the graphics chip busy for seconds, and
// in the middle of a call the picture would stand still for that long (measured: up to 8 s).
setTimeout(async () => {
  trackerReady ||= tracker.init().catch(() => { trackerReady = null; });
  await trackerReady;
  if (draws && !navigator.connection?.saveData) net.load();
}, 400);
const READY_MS = 20_000; // a guest waits at most this long for the networks before joining

// ---- meters -----------------------------------------------------------------------------------
const rate = (log, now, ms = 2000) => {
  while (log.length && log[0][0] < now - ms) log.shift();
  return (log.reduce((n, x) => n + x[1], 0) * 8000) / ms;
};
// The truth meter's last check: the score, and the two pictures it is about.
function showTruth(c, r) {
  if (c !== call) return;
  if (r.sure) c.tell({ match: r.score });
  c.match = r.sure ? { at: performance.now(), score: r.score, still: r.still } : null;
  $('truth').hidden = false;
  $('sMatch').textContent = r.sure ? `${r.score} %` : 'not sure yet';
  $('sMatch2').textContent = Number.isFinite(r.error) ? `last picture: points off by ${(100 * r.error).toFixed(1)} % of the eye distance, whole face by ${(100 * r.shift).toFixed(1)} %` : 'no face found in the drawing';
  $('sStill').textContent = r.still === null ? '' : `a photo that never moves: ${r.still} %`;
  for (const [id, from] of [['truthCam', r.camera], ['truthDrawn', r.drawn]]) $(id).getContext('2d').drawImage(from, 0, 0, 192, 192);
}
function showTheirMatch(c) {
  const [at, score] = c.theirMatch || [], fresh = at && !c.showsDirect && performance.now() - at < 15_000 && ['photo', 'face'].includes(c.receiver.mode);
  $('theirMatch').hidden = !fresh;
  if (fresh) $('theirMatch').textContent = `${score} % match with their camera`;
}
async function showStats(c) {
  showTheirMatch(c);
  const now = performance.now(), inBps = rate(c.inLog, now), s = c.link.stats, video = c.theyDirect || c.theyCompare ? rate(c.pxLog, now) : 0;
  // Ordinary video had started and then stopped arriving: ask the other side to let it rest.
  // Weak internet, not a busy device: the video is missing although the tiny motion packets still arrive.
  const missing = c.theyDirect && now - c.t0 > 12_000 && c.pxIn.lastFrameAt && (c.pxLog.at(-1)?.[0] ?? 0) < now - 600 && (c.inLog.at(-1)?.[0] ?? 0) > now - 500;
  c.starved = missing ? (c.starved || 0) + 1 : 0;
  if (c.starved === STARVED) { c.tell({ weak: 1 }); $('note').textContent = 'The internet got weak, so the drawn face took over.'; }
  c.tell({ ask: now });
  const m = c.sender.show === 'photo' && c.match && now - c.match.at < 15_000 ? c.match : null;
  graph.data.add(now, { sent: c.link.bitrate(now), limit: c.link.capacityBps, match: m && m.score, still: m && m.still });
  if (!$('info').hidden) graph.draw();
  const late = c.delay.median();
  $('sDelay').textContent = late === null ? '–' : `${Math.round(late)} ms`;
  if (c.showsDirect) { $('sDelay').textContent = '–'; $('sDelay2').textContent = 'ordinary video on a strong link'; }
  else if (c.receiver.mode === 'face') $('sDelay2').textContent = `realistic face, ${((((c.receiver.faces || 0) - (c.faces || 0)) * 1000) / (now - (c.facesAt || now - 500))).toFixed(0)} pictures/s`;
  else $('sDelay2').textContent = 'their camera frame to your screen';
  c.faces = c.receiver.faces || 0;
  c.facesAt = now;
  $('sOut').textContent = fmt(c.link.bitrate(now));
  $('sOut2').textContent = c.sender.outbox.pending ? `picture on its way, ${(c.sender.outbox.left / 1024).toFixed(1)} kB left` : `${s.lostRandom + s.lostOverflow} of ${s.sent} packets lost to the limit`;
  $('sIn').textContent = fmt(inBps);
  $('inRate').hidden = c.theyDirect || $('kind').hidden || ($('limit').value === '4' && !c.pxIn.lastFrameAt); // the numbers belong to the weak link; at best quality there is only the picture
  $('inRate').textContent = fmt(inBps);
  $('sIn2').textContent = `${c.receiver.pictures} picture message${c.receiver.pictures === 1 ? '' : 's'} so far`;
  const quiet = c.receiver.mode ? c.receiver.decoder.silenceMs(now) : 0;
  $('silent').className = 'linkstate ' + (quiet > 1500 && !c.theyDirect && !c.showsDirect ? 'on ok' : '');
  $('silent').textContent = `no data for ${(quiet / 1000).toFixed(1)} s · predicting`;
  if (c.theyCompare) {
    $('pxRate').textContent = fmt(video);
    const f = c.pxIn.frozenMs(now);
    $('pxState').className = 'linkstate ' + (f > 600 ? 'on bad' : '');
    $('pxState').textContent = f === Infinity ? 'no picture yet' : `frozen for ${(f / 1000).toFixed(1)} s`;
  }
  const t = await c.peer.traffic().catch(() => null);
  if (c !== call || !t) return;
  if (c.wire) $('sWire').textContent = fmt(((t.sent - c.wire.sent) * 8000) / (now - c.wire.at));
  c.wire = { sent: t.sent, at: now };
  $('sRtt').textContent = t.rttMs === null ? '–' : t.rttMs < 1 ? '< 1 ms' : `${t.rttMs.toFixed(0)} ms`;
  $('sRoute').textContent = t.route === 'relay' ? 'through an encrypted relay' : `direct, ${t.route}`;
}

// ---- start and end ----------------------------------------------------------------------------
async function endCall() {
  const c = call;
  call = null;
  if (c) {
    c.slides.stop();
    c.sender.reset();
    c.truth.close();
    c.awake?.release().catch(() => {});
    c.timer?.terminate();
    clearInterval(c.stats);
    c.mic?.getTracks().forEach((t) => t.stop());
    c.pxOut.stop();
    c.pxIn.stop();
    c.receiver.close();
    c.peer.close();
    clearTimeout(c.patience);
    c.relay?.close();
    if (c.audio) c.audio.srcObject = null;
  }
  picture?.stop();
  picture = null;
}
async function finish(message) {
  if (!call) return;
  await endCall();
  $('inCall').hidden = true;
  $('setup').hidden = false;
  $('pixelPanel').hidden = true;
  $('screen').classList.remove('two');
  $('slidePanel').hidden = $('slideMenu').hidden = $('slideTurn').hidden = true;
  $('screen').classList.remove('slides');
  $('pixelCanvas').classList.remove('on');
  $('faceStage').classList.remove('tall');
  $('slideText').textContent = 'Share a slide';
  $('slideBtn').setAttribute('aria-pressed', false);
  $('replyBox').hidden = true;
  greet(null);
  showMic(false);
  for (const id of ['inviteOut', 'replyIn', 'inviteIn', 'replyOut']) $(id).value = '';
  history.replaceState(null, '', location.pathname);
  step('step1');
  $('err').textContent = message;
}

async function copy(button, text) {
  const was = button.textContent;
  try { await navigator.clipboard.writeText(text); button.textContent = 'Copied'; } catch { button.textContent = 'Select the text and copy it'; }
  setTimeout(() => { button.textContent = was; }, 1500);
}
const busy = (button, work, says = '') => async () => {
  button.disabled = true;
  const was = button.textContent;
  if (says) button.textContent = says;
  try { await work(); } catch (e) { fail(e); } finally { button.disabled = false; if (button.textContent === says) button.textContent = was; }
};

let code = '';
$('inviteBtn').onclick = busy($('inviteBtn'), async () => {
  const c = await prepare();
  code = await c.peer.invite();
  step('stepInvite');
  $('inviteOut').value = `${location.origin}${location.pathname}#i=${code}`;
});
$('joinBtn').onclick = () => step('stepJoin');
$('replyBtn').onclick = busy($('replyBtn'), async () => {
  $('replyBox').hidden = true;
  await unpackInvite($('inviteIn').value, 'offer'); // a wrong code is refused before the camera opens
  const c = await prepare();
  try { $('replyOut').value = await c.peer.reply($('inviteIn').value); } catch (e) { await endCall(); throw e; }
  $('replyBox').hidden = false;
});
$('connectBtn').onclick = busy($('connectBtn'), async () => {
  if (!call) throw new Error('This invite is no longer open. Reload the page and make a new one.');
  await call.peer.accept($('replyIn').value);
  $('err').textContent = 'Connecting…';
});
$('copyInvite').onclick = () => copy($('copyInvite'), $('inviteOut').value);
$('copyInviteCode').onclick = () => copy($('copyInviteCode'), code);
$('copyReply').onclick = () => copy($('copyReply'), $('replyOut').value);

// ---- meeting links ----------------------------------------------------------------------------
function closeMeeting() { meeting?.close(); meeting = null; }
async function leave(error) {
  closeMeeting();
  await endCall();
  step('step1');
  if (error) fail(error);
}

let invited = null; // the secret of the link this page was opened with
function greet(secret) {
  invited = secret;
  $('hello').textContent = secret ? 'You are invited to a call' : 'Video calls for a weak signal';
  $('newBtn').textContent = secret ? 'Join the call' : 'Start a meeting';
  $('joinRow').hidden = !!secret;
}

async function meet(role, secret) {
  closeMeeting();
  const url = `${location.origin}${location.pathname}#m=${secret}`;
  const says = {
    host: { waiting: 'Waiting for the other person to open the link…', found: 'They are here. Connecting…' },
    guest: { waiting: 'Waiting for the person who sent the link. Keep this page open…', found: 'Found them. Connecting…' },
  }[role];
  let used = false;
  const m = (meeting = new Meeting({ secret, role, on: {
    state: (s) => { $('meetState').textContent = says[s]; },
    error: leave,
    // Every visitor gets a connection of their own, so one who reloads the page can come in again.
    guest: async () => {
      const c = used ? await prepare() : call;
      used = true;
      Object.assign(c, { secret, role });
      return c.peer.invite();
    },
    invite: async (code) => {
      const c = Object.assign(call, { secret, role }), reply = await c.peer.reply(code);
      c.patience = setTimeout(goRound, PATIENCE_MS, c);
      return reply;
    },
    reply: async (code) => { const c = call; c.patience = setTimeout(goRound, PATIENCE_MS, c); await c.peer.accept(code); },
  } }));
  try { await prepare(); } catch (e) { closeMeeting(); throw e; }
  if (m !== meeting) return;
  $('meetTitle').textContent = role === 'host' ? 'Your meeting is ready' : 'Joining the call';
  $('shareBox').hidden = role !== 'host';
  $('meetState').textContent = 'Opening the meeting…';
  if (role === 'host') {
    $('meetUrl').textContent = url;
    drawQr($('meetQr'), url);
    $('shareMeet').hidden = !navigator.share;
  }
  step('stepMeet');
  if (role === 'guest' && draws) {
    $('meetState').textContent = 'Getting your device ready, a few seconds the first time…';
    await Promise.race([net.load(), new Promise((r) => setTimeout(r, READY_MS))]);
    if (m !== meeting) return;
  }
  await m.open();
}
$('newBtn').onclick = busy($('newBtn'), () => (invited ? meet('guest', invited) : meet('host', newSecret())), 'Opening your camera…');
$('joinLinkBtn').onclick = busy($('joinLinkBtn'), async () => {
  const secret = secretOf($('linkIn').value);
  if (!secret) throw new Error('That is not a complete meeting link. Copy all of it and paste it again.');
  await meet('guest', secret);
});
$('linkIn').addEventListener('keydown', (e) => { if (e.key === 'Enter') $('joinLinkBtn').click(); });
$('copyMeet').onclick = () => copy($('copyMeet'), $('meetUrl').textContent);
$('shareMeet').onclick = () => navigator.share({ title: 'Anamnesis Call', url: $('meetUrl').textContent }).catch(() => {});
$('cancelMeet').onclick = () => leave();

// Opened from a link: the source and look can still be chosen before joining.
function fromLink() {
  if (call || meeting) return;
  greet(location.hash.startsWith('#m=') ? secretOf(location.hash) : null);
  if (location.hash.startsWith('#m=') && !invited) fail(new Error('That meeting link is not complete. Ask for it again.'));
  if (location.hash.startsWith('#i=')) {
    $('inviteIn').value = location.hash.slice(3);
    step('stepJoin');
  }
}
window.addEventListener('hashchange', fromLink);
fromLink();
faceNetState().then((s) => { $('lockNote').hidden = s !== 'locked'; });

if (import.meta.env.DEV) window.anamnesisCall = { get call() { return call; } };
