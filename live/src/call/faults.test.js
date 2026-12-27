// Anamnesis, (c) 2026 the Anamnesis team. See LICENSE.
import test from 'node:test';
import assert from 'node:assert/strict';
import { Faults, FAULTS } from './faults.js';
import { Recent } from './match.js';
import { splitMotion } from './wire.js';

const make = () => {
  const ended = [];
  return { ended, f: new Faults({ take: (b) => !!splitMotion(b), done: (...x) => ended.push(x) }) };
};

test('a fault starts once, does its work and ends by itself', () => {
  const { f, ended } = make();
  assert.equal(f.start('nothing', 0), false);
  assert.ok(f.start('cut', 1000));
  assert.equal(f.start('junk', 1100), false, 'one at a time');
  assert.ok(f.blocks(1001) && f.blocks(3999) && !f.blocks(4000));
  f.tick(3999);
  assert.equal(ended.length, 0);
  f.tick(4000);
  assert.deepEqual(ended, [['cut', 'Link back. 2 messages were lost.']]);
  assert.ok(!f.blocks(4001) && f.start('freeze', 5000) && f.frozen);
  f.tick(5000 + FAULTS.freeze.ms);
  assert.ok(!f.frozen);
});

test('random bytes are counted, and nearly all are refused', () => {
  const { f, ended } = make();
  f.start('junk', 0);
  for (let t = 0; t < 3000; t += 16) f.tick(t);
  f.tick(3000);
  assert.equal(f.tried, 188 * 40);
  assert.ok(f.accepted < f.tried * 0.05, `${f.accepted} accepted`);
  assert.equal(ended[0][0], 'junk');
});

test('the truth meter gives a number only when its checks agree', () => {
  const r = new Recent();
  r.add(88); r.add(90);
  assert.equal(r.sure, false);
  r.add(86);
  assert.equal(r.sure, true);
  r.add(20);
  assert.equal(r.sure, false);
});
