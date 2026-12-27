// Anamnesis, (c) 2026 the Anamnesis team. See LICENSE.
// A direct, encrypted connection between two browsers (WebRTC). No server carries the call.

import { packInvite, unpackInvite, safetyCode } from './invite.js';

// Five channels with fixed numbers, so neither side has to announce them.
// Motion and ordinary-video packets are never sent again: late ones are worthless.
const CHANNELS = {
  motion: { id: 0, ordered: false, maxRetransmits: 0 },
  pixels: { id: 1, ordered: true, maxRetransmits: 0 },
  picture: { id: 2, ordered: true },
  control: { id: 3, ordered: true },
  slide: { id: 4, ordered: true },
};
const IP_UDP = 28; // bytes of internet headers per packet, which the browser does not count

const PATIENCE_MS = 6000;

export class Peer {
  // on: { state(s), message(channel, data), audio(stream) }
  constructor({ stun = false, on }) {
    this.on = on;
    this.pc = new RTCPeerConnection({ iceServers: stun ? [{ urls: 'stun:stun.l.google.com:19302' }] : [] });
    this.ch = {};
    for (const [name, o] of Object.entries(CHANNELS)) {
      const c = this.pc.createDataChannel(name, { negotiated: true, ...o });
      c.binaryType = 'arraybuffer';
      c.onmessage = (e) => on.message(name, typeof e.data === 'string' ? e.data : new Uint8Array(e.data));
      this.ch[name] = c;
    }
    const all = Object.values(this.ch);
    for (const c of all) {
      c.onopen = () => { if (all.every((x) => x.readyState === 'open')) on.state('open'); };
      c.onclose = () => this.lost(); // the other side is gone, or has changed to the relay
    }
    // Browsers take up to half a minute to call a connection failed. After a few seconds without contact we do.
    this.pc.onconnectionstatechange = () => {
      const s = this.pc.connectionState;
      clearTimeout(this.wait);
      if (s === 'disconnected') this.wait = setTimeout(() => this.lost(), PATIENCE_MS);
      else if (s === 'failed') this.lost(); else on.state(s);
    };
    this.pc.ontrack = (e) => on.audio(new MediaStream([e.track]));
  }

  async invite() {
    this.pc.addTransceiver('audio', { direction: 'sendrecv' });
    await this.pc.setLocalDescription(await this.pc.createOffer());
    return this.code();
  }

  async reply(inviteText) {
    await this.pc.setRemoteDescription(await unpackInvite(inviteText, 'offer'));
    for (const t of this.pc.getTransceivers()) t.direction = 'sendrecv';
    await this.pc.setLocalDescription(await this.pc.createAnswer());
    return this.code();
  }

  async accept(replyText) {
    await this.pc.setRemoteDescription(await unpackInvite(replyText, 'answer'));
  }

  // The code carries every address at once, so one message each way is enough.
  async code() {
    if (this.pc.iceGatheringState !== 'complete') {
      await new Promise((done) => {
        const t = setTimeout(done, 4000);
        this.pc.addEventListener('icegatheringstatechange', () => {
          if (this.pc.iceGatheringState === 'complete') { clearTimeout(t); done(); }
        });
      });
    }
    return packInvite(this.pc.localDescription);
  }

  // The same on both screens only if nobody sits between the two devices.
  safety() { return safetyCode(this.pc.localDescription.sdp, this.pc.remoteDescription.sdp); }

  send(name, data) {
    const c = this.ch[name];
    if (c.readyState !== 'open' || c.bufferedAmount > 200_000) return false;
    c.send(data);
    return true;
  }

  // The microphone track, or null to stop sending sound.
  async setVoice(track) {
    const s = this.pc.getTransceivers()[0]?.sender;
    if (!s) return;
    await s.replaceTrack(track);
    const p = s.getParameters();
    if (p.encodings?.length) {
      p.encodings[0].maxBitrate = 16000;
      await s.setParameters(p).catch(() => {});
    }
  }

  // Everything on the wire, internet headers included.
  async traffic() {
    const r = await this.pc.getStats();
    let pair = null, t = null;
    for (const s of r.values()) if (s.type === 'transport') t = s;
    if (t?.selectedCandidatePairId) pair = r.get(t.selectedCandidatePairId);
    if (!pair) return null;
    const packets = t.packetsSent ?? pair.packetsSent ?? 0;
    return {
      sent: (t.bytesSent ?? 0) + packets * IP_UDP,
      received: (t.bytesReceived ?? 0) + (t.packetsReceived ?? pair.packetsReceived ?? 0) * IP_UDP,
      rttMs: pair.currentRoundTripTime === undefined ? null : pair.currentRoundTripTime * 1000,
      route: r.get(pair.localCandidateId)?.candidateType === 'host' && r.get(pair.remoteCandidateId)?.candidateType === 'host' ? 'same network' : 'internet',
    };
  }

  lost() {
    if (this.closed) return;
    this.close();
    this.on.state('failed');
  }

  close() {
    this.closed = true;
    clearTimeout(this.wait);
    this.pc.onconnectionstatechange = null;
    this.pc.close();
  }
}
