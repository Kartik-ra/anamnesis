// Anamnesis, (c) 2026 Team Sacred_coders. See LICENSE.
// The two-device call page: connects the camera, the sender, the connection and the receiver.

import { asset } from '../base.js';
import { FaceTracker } from '../capture/face.js';
import { SimulatedLink } from '../net/channel.js';
import { PixelCall } from '../net/pixelcall.js';
import { PhotoRenderer } from '../render/photoRenderer.js';
import { FilmAvatar } from '../render/film.js';
import { Peer } from './peer.js';
import { Sender } from './sender.js';
import { Receiver } from './receiver.js';
import { unpackInvite } from './invite.js';

const $ = (id) => document.getElementById(id);
const LIMITS = [[2_000_000, 0], [100_000, 0], [30_000, 0.05], [8000, 0.2], [5000, 0.35]];
const fmt = (b) => (b >= 1e6 ? (b / 1e6).toFixed(2) + ' Mb/s' : b >= 1e4 ? Math.round(b / 1e3) + ' kb/s' : (b / 1e3).toFixed(1) + ' kb/s');

const tracker = new FaceTracker((r) => call?.sender.onTrack(r));
const photo = new PhotoRenderer($('photoCanvas'));
const film = new FilmAvatar($('filmCanvas'));
let trackerReady = null;
let call = null; // everything that belongs to one call
let picture = null; // { video, stop() }

const fail = (e) => { console.error(e); $('err').textContent = e.message || String(e); };
const step = (id) => { for (const s of ['step1', 'stepInvite', 'stepJoin']) $(s).hidden = s !== id; $('err').textContent = ''; };

// ---- this device's picture ------------------------------------------------------------------
async function openPicture(kind) {
  const video = $('self');
  if (kind === 'camera') {
    if (!navigator.mediaDevices) throw new Error('The camera needs a secure page: open it as http://localhost or https.');
    let stream;
    try {
      stream = await navigator.mediaDevices.getUserMedia({ video: { width: 640, height: 480, frameRate: 30 }, audio: false });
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
  const c = (call = { link, linkP, open: false, inLog: [], pxLog: [], timer: null, mic: null, compare: false, theyCompare: false });
  const tell = (m) => c.peer.send('control', JSON.stringify(m));
  c.tell = tell;
  c.peer = new Peer({ stun: $('stun').checked, on: { state: (s) => onState(c, s), message: (ch, d) => onMessage(c, ch, d), audio: (s) => { c.audio = new Audio(); c.audio.srcObject = s; c.audio.play().catch(() => {}); } } });
  c.sender = new Sender({ tracker, link, note: (t) => { $('note').textContent = t; } });
  c.sender.blur = $('blur').checked;
  c.sender.onNoToon = () => { $('note').textContent = 'The cartoon network cannot run on this device; showing the 3D character instead.'; setShow('cartoon'); };
  c.receiver = new Receiver({ tracker, photo, film, reply: tell });
  link.onDeliver = (p) => c.peer.send(p.motion ? 'motion' : 'picture', p.motion || p.picture);
  // Ordinary video for comparison: one half encodes here, the other half decodes what they send.
  c.pxOut = new PixelCall(document.createElement('canvas'), linkP);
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

function onState(c, s) {
  if (c !== call) return;
  if (s === 'open') return begin(c);
  if (s === 'failed') {
    if (c.open) finish('The connection was lost.');
    else endCall().then(() => fail(new Error('The two devices could not reach each other. Put both on the same Wi-Fi or phone hotspot, or tick "different networks", then start again.')));
  }
}

function begin(c) {
  c.open = true;
  $('err').textContent = '';
  for (const id of ['sOut', 'sIn', 'sWire', 'sRtt', 'inRate']) $(id).textContent = '–';
  $('setup').hidden = true;
  $('inCall').hidden = false;
  $('wait').hidden = false;
  $('safety').textContent = '…';
  c.peer.safety().then((s) => { $('safety').textContent = s; }).catch(() => { $('safety').textContent = 'not available'; });
  $('note').textContent = 'Look at the camera, mouth closed: taking your first picture…';
  $('limit').value = '0';
  applyLimit(0);
  setShow($('show').value);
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
      $('photoCanvas').hidden = mode !== 'photo';
      $('filmCanvas').hidden = mode !== 'film';
      photo.resize();
    }
    const t = performance.now();
    c.receiver.frame(t, (t - c.last) / 1000);
    c.last = t;
    requestAnimationFrame(draw);
  });
}

function onMessage(c, channel, data) {
  if (c !== call) return;
  const now = performance.now();
  if (channel === 'control') {
    let m;
    try { m = JSON.parse(data); } catch { return; }
    if (!m || typeof m !== 'object') return;
    if (m.have) c.sender.confirmed(m.have);
    if (m.refused) c.sender.refused(m.refused);
    if (m.resync) c.sender.resync();
    if (Array.isArray(m.lost) && m.lost.length < 128) c.sender.lost(m.lost);
    if (m.key) c.pxOut.needKey = true;
    if (Number.isInteger(m.limit) && LIMITS[m.limit]) { $('limit').value = String(m.limit); applyLimit(+m.limit); }
    if (m.compare !== undefined) showCompare(c, !!m.compare);
    if (m.bye) finish('The other person ended the call.');
    return;
  }
  if (typeof data === 'string') return;
  if (channel === 'pixels') {
    if (data.length < 14 || !c.theyCompare) return;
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
}

function tick(c) {
  if (c !== call) return;
  const now = performance.now();
  c.sender.tick(now, picture.video);
  c.link.pump(now);
  if (c.compare) c.pxOut.tick(now);
  c.linkP.pump(now);
}

// ---- controls ---------------------------------------------------------------------------------
function applyLimit(i) {
  const [bps, loss] = LIMITS[i];
  for (const l of [call.link, call.linkP]) Object.assign(l, { capacityBps: bps, lossRate: loss, bursty: loss > 0 });
  call.pxOut.setBitrate(Math.min(bps, 700_000)); // an ordinary call uses about this much on a good link
}

async function setShow(v) {
  $('showLive').value = $('show').value = v;
  if (v !== 'photo' && call.compare) await setCompare(false); // ordinary video would show the real face
  call.sender.setShow(v);
}

async function setCompare(on) {
  const c = call;
  if (on && c.sender.blur) {
    $('compare').checked = false;
    $('note').textContent = 'Ordinary video would show your room. Turn off the blur first to compare.';
    return;
  }
  c.compare = on;
  $('compare').checked = on;
  if (on) {
    if (c.sender.show !== 'photo') setShow('photo');
    await c.pxOut.start(picture.video, Math.min(c.link.capacityBps, 700_000));
  } else {
    c.pxOut.stop();
    Object.assign(c.linkP, { inFlight: [], busyUntil: 0, lastDelivery: 0 }); // camera video still waiting is thrown away
  }
  c.tell({ compare: on });
}

async function showCompare(c, on) {
  if (on && !c.theyCompare) await c.pxIn.start(null, 100_000);
  if (!on && c.theyCompare) c.pxIn.stop();
  c.theyCompare = on;
  $('pixelPanel').hidden = !on;
  $('screen').classList.toggle('two', on);
  requestAnimationFrame(() => photo.resize());
}

$('showLive').addEventListener('change', () => call && setShow($('showLive').value));
$('compare').addEventListener('change', () => call && setCompare($('compare').checked).catch(fail));
$('limit').addEventListener('change', () => { if (call) { applyLimit(+$('limit').value); call.tell({ limit: +$('limit').value }); } });
$('blur').addEventListener('change', async () => { if (call) { call.sender.blur = $('blur').checked; if (call.sender.blur && call.compare) await setCompare(false); if (call && call.sender.show !== 'cartoon') call.sender.setShow(call.sender.show); } });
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
    $('micBtn').textContent = c.mic ? 'Turn off microphone' : 'Turn on microphone';
  } catch (e) {
    $('note').textContent = 'The microphone could not be opened: ' + (e.message || e);
  } finally {
    $('micBtn').disabled = false;
  }
});
$('endBtn').addEventListener('click', () => { call?.tell({ bye: 1 }); setTimeout(() => finish('Call ended. Camera and microphone are off.'), 100); });
window.addEventListener('pagehide', () => call?.tell?.({ bye: 1 }));
window.addEventListener('resize', () => photo.resize());

// ---- meters -----------------------------------------------------------------------------------
const rate = (log, now, ms = 2000) => {
  while (log.length && log[0][0] < now - ms) log.shift();
  return (log.reduce((n, x) => n + x[1], 0) * 8000) / ms;
};
async function showStats(c) {
  const now = performance.now(), inBps = rate(c.inLog, now), s = c.link.stats;
  $('sOut').textContent = fmt(c.link.bitrate(now));
  $('sOut2').textContent = c.sender.outbox.pending ? `picture on its way, ${(c.sender.outbox.left / 1024).toFixed(1)} kB left` : `${s.lostRandom + s.lostOverflow} of ${s.sent} packets lost to the limit`;
  $('sIn').textContent = $('inRate').textContent = fmt(inBps);
  $('sIn2').textContent = `${c.receiver.pictures} picture message${c.receiver.pictures === 1 ? '' : 's'} so far`;
  const quiet = c.receiver.mode ? c.receiver.decoder.silenceMs(now) : 0;
  $('silent').className = 'linkstate ' + (quiet > 1500 ? 'on ok' : '');
  $('silent').textContent = `no data for ${(quiet / 1000).toFixed(1)} s · predicting`;
  if (c.theyCompare) {
    $('pxRate').textContent = fmt(rate(c.pxLog, now));
    const f = c.pxIn.frozenMs(now);
    $('pxState').className = 'linkstate ' + (f > 600 ? 'on bad' : '');
    $('pxState').textContent = f === Infinity ? 'no picture yet' : `frozen for ${(f / 1000).toFixed(1)} s`;
  }
  const t = await c.peer.traffic().catch(() => null);
  if (c !== call || !t) return;
  if (c.wire) $('sWire').textContent = fmt(((t.sent - c.wire.sent) * 8000) / (now - c.wire.at));
  c.wire = { sent: t.sent, at: now };
  $('sRtt').textContent = t.rttMs === null ? '–' : t.rttMs < 1 ? '< 1 ms' : `${t.rttMs.toFixed(0)} ms`;
  $('sRoute').textContent = `direct, ${t.route}`;
}

// ---- start and end ----------------------------------------------------------------------------
async function endCall() {
  const c = call;
  call = null;
  if (c) {
    c.sender.reset();
    c.timer?.terminate();
    clearInterval(c.stats);
    c.mic?.getTracks().forEach((t) => t.stop());
    c.pxOut.stop();
    c.pxIn.stop();
    c.receiver.close();
    c.peer.close();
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
  $('compare').checked = false;
  $('replyBox').hidden = true;
  $('micBtn').textContent = 'Turn on microphone';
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
const busy = (button, work) => async () => {
  button.disabled = true;
  try { await work(); } catch (e) { fail(e); } finally { button.disabled = false; }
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

// Opened from an invite link: the source and look can still be chosen before replying.
if (location.hash.startsWith('#i=')) {
  $('inviteIn').value = location.hash.slice(3);
  $('joinBtn').className = 'primary';
  $('inviteBtn').className = '';
  $('joinBtn').textContent = 'Join this call';
}

if (import.meta.env.DEV) window.anamnesisCall = { get call() { return call; } };
