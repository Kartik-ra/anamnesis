// Anamnesis, (c) 2026 the Anamnesis team. See LICENSE.
// The lever and the slow-device rules: no drop to a stand-in or to the bent photo that could have been avoided.
import { test } from 'node:test';
import assert from 'node:assert/strict';
import { Sender } from './sender.js';
import { Receiver } from './receiver.js';

const armed = (o) => Object.getOwnPropertyDescriptor(Sender.prototype, 'armed').get.call({ show: 'photo', net: {}, active: null, noFace: false, ...o });

test('the lever waits until the drawn face can take over at full quality', () => {
  assert.equal(armed({}), false); // no photo yet
  assert.equal(armed({ active: {} }), false); // photo there, realistic face still being prepared
  assert.equal(armed({ active: { box: {} } }), true);
  assert.equal(armed({ active: {}, noFace: true }), true); // the other device cannot draw it: nothing to wait for
  assert.equal(armed({ active: {}, net: { failed: true } }), true); // this device cannot measure it
  assert.equal(armed({ show: 'toon', active: {} }), true);
  assert.equal(armed({ show: 'cartoon', lookSent: true }), true);
});

test('a slow moment costs the realistic face only for a few seconds, and a hopeless device is not asked for ever', async (t) => {
  t.mock.timers.enable({ apis: ['setTimeout'] });
  const said = [], net = { ready: true, load: () => new Promise(() => {}), setPhoto: async () => {} };
  const L3 = new Float32Array(478 * 3).map((_, i) => 100 + (i % 97));
  const r = new Receiver({ net, reply: (m) => said.push(m) });
  r.base = { epoch: 4, L3, W: 640, H: 480, ready: true };
  for (let k = 0; k < 4; k++) {
    r.rest(r.base);
    assert.equal(r.base.ready, false);
    t.mock.timers.tick(8000);
    await r.queue;
  }
  assert.equal(said.filter((m) => m.plain).length, 4);
  assert.equal(said.filter((m) => m.face === 4).length, 3);
});
