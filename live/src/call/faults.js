// Anamnesis, (c) 2026 the Anamnesis team. See LICENSE.
// Break the call on purpose, to see what happens. Every fault acts on this device only and ends by itself.
//   cut      nothing from the other device gets in, neither ours nor the ordinary video
//   junk     random bytes arrive as if they were motion
//   freeze   the second receiver of the truth meter stops moving: does the meter notice?

export const FAULTS = {
  cut: { ms: 3000, says: 'Link cut for 3 seconds. The face goes on by prediction, then catches up.' },
  junk: { ms: 3000, says: 'Random bytes are arriving instead of motion.' },
  freeze: { ms: 24_000, says: 'The face that the truth meter checks is frozen for 24 seconds. Its score should fall.' },
};
const JUNK = 40; // messages per call of junk(), about 60 calls a second

export class Faults {
  // take(bytes): gives a motion message to the receiver, true if it was accepted.
  // done(name, text): a fault has ended.
  constructor({ take, done }) {
    Object.assign(this, { take, done, name: null, until: 0, tried: 0, accepted: 0, held: 0 });
  }

  start(name, now) {
    if (this.name || !FAULTS[name]) return false;
    Object.assign(this, { name, until: now + FAULTS[name].ms, tried: 0, accepted: 0, held: 0 });
    return true;
  }

  // Must a message that has just arrived be thrown away?
  blocks(now) {
    if (this.name !== 'cut' || now >= this.until) return false;
    this.held++;
    return true;
  }

  get frozen() { return this.name === 'freeze'; }

  tick(now, random = Math.random) {
    if (!this.name) return;
    if (now < this.until) {
      if (this.name === 'junk') for (let k = 0; k < JUNK; k++) {
        this.tried++;
        if (this.take(Uint8Array.from({ length: 1 + Math.floor(random() * 90) }, () => Math.floor(random() * 256)), now)) this.accepted++;
      }
      return;
    }
    const name = this.name, n = (x) => x.toLocaleString('en');
    this.name = null;
    this.done(name, {
      cut: `Link back. ${n(this.held)} messages were lost.`,
      junk: `${n(this.tried)} random messages arrived, ${n(this.tried - this.accepted)} were refused.`,
      freeze: 'The face that the truth meter checks moves again.',
    }[name]);
  }
}
