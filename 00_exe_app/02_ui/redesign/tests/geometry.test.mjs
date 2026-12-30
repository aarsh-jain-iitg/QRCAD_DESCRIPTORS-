// node --test 00_exe_app/02_ui/redesign/tests/geometry.test.mjs
import test from 'node:test';
import assert from 'node:assert/strict';
import { buildSeconds, roughTime, levelBars, groupHits, rowLabel, sizeNote, sizeFormat, newest, outline, sharpEdges, strokes,
  sheetLayout } from '../geometry.js';

// open cylinder along z, radius 1, height 2, no caps
function cylinder(n) {
  const out = [], p = (k, z) => [Math.cos(2 * Math.PI * k / n), Math.sin(2 * Math.PI * k / n), z];
  for (let k = 0; k < n; k++) out.push(p(k, 0), p(k + 1, 0), p(k + 1, 2), p(k, 0), p(k + 1, 2), p(k, 2));
  return new Float32Array(out.flat());
}
function box(l, w, h) {
  const v = [0, 1, 2, 3, 4, 5, 6, 7].map(i => [i & 1 ? l : 0, i & 2 ? w : 0, i & 4 ? h : 0]);
  return new Float32Array([[0, 2, 3, 1], [4, 5, 7, 6], [0, 1, 5, 4], [2, 6, 7, 3], [0, 4, 6, 2], [1, 3, 7, 5]]
    .flatMap(([a, b, c, d]) => [a, b, c, a, c, d]).flatMap(i => v[i]));
}

test('build time counts the extra Fast pass', () => {
  assert.equal(Math.round(buildSeconds(713, 342, 300, 8, true)), 30);
  assert.equal(Math.round(buildSeconds(713, 2541, 300, 8, false)), 253);
});
test('times read like speech', () => {
  assert.deepEqual([30, 98, 253, 9000].map(roughTime), ['30 seconds', '1½ minutes', '4 minutes', '2½ hours']);
  assert.deepEqual([0, 59, 3590, 3600].map(roughTime), ['5 seconds', '1 minute', '1 hour', '1 hour']);
});
test('Fast fills first, then the rest together', () => {
  const order = ['fast', 'balanced', 'high', 'maximum'];
  const s = j => levelBars(j, order).map(b => [b.state, b.fraction]);
  assert.deepEqual(s({level: 'high', pass: 'fast', ready: [], done: 5, total: 10}),
    [['running', .5], ['waiting', 0], ['waiting', 0]]);
  assert.deepEqual(s({level: 'high', pass: 'high', ready: ['fast'], done: 5, total: 10}),
    [['ready', 1], ['running', .5], ['running', .5]]);
});
test('rows with the same name show their folder', () => {
  const hits = [{name: 'a.stl', id: 'lib/x/a.stl'}, {name: 'a.stl', id: 'lib/y/a.stl'}, {name: 'b.stl', id: 'lib/x/b.stl'}];
  assert.deepEqual(hits.map(h => rowLabel(h, hits).folder), ['x', 'y', null]);
  const deep = [{name: 'a.stl', id: 'lib/x/s/a.stl'}, {name: 'a.stl', id: 'lib/y/s/a.stl'}];
  assert.deepEqual(deep.map(h => rowLabel(h, deep).folder), ['x/s', 'y/s']);
});
test('size in words', () => {
  assert.deepEqual([1, 1.004, 1.59, .71].map(sizeNote), ['Same size', 'Same size', '1.6× bigger', '0.71× the size']);
  assert.deepEqual([1.03, .97, .04, 9.97, 23.4, null].map(sizeNote),
    ['Slightly bigger', 'Slightly smaller', '0.04× the size', '10× bigger', '23× bigger', '']);
});
test('sizes keep their digits whatever unit the file is in', () => {
  const part = (length, width = length, height = length) => ({length, width, height});
  const mm = sizeFormat(part(52.31), part(86)), inch = sizeFormat(part(2.06), part(1)), metre = sizeFormat(part(.0523), part(.086));
  assert.deepEqual([mm.show(52.31), inch.show(2.06), metre.show(.0523)], ['52.3', '2.06', '0.0523']);
  assert.deepEqual([mm.same(.04), mm.same(33), inch.same(.04), metre.same(.0337), metre.same(.00001)], [true, false, false, false, true]);
});
test('a late reply is marked stale', async () => {
  const latest = newest(); let slow;
  const first = latest(new Promise(r => { slow = r; })), second = latest(Promise.resolve('new'));
  slow('old');
  assert.equal((await first).stale, true); assert.deepEqual(await second, {stale: false, value: 'new'});
});
test('groups follow the same flag', () => {
  const g = groupHits([{same: true}, {same: false}]); assert.deepEqual([g.same.length, g.similar.length], [1, 1]);
});
test('a cylinder seen from the side has two outline edges', () => {
  assert.equal(outline(cylinder(32), [0, 1, 0]).length / 6, 2);
  assert.equal(outline(cylinder(32), [0, 0, 1]).length, 0);
  assert.equal(sharpEdges(cylinder(32)).length / 6, 64);          // the two open rims
});
test('both parts share one scale and stay inside the sheet', () => {
  const yours = {length: 52.3, width: 37.5, height: 35}, match = {length: 86, width: 56, height: 55};
  const s = sheetLayout(yours, match, 760, 836);
  assert.equal(Object.keys(s.views).length, 6);
  for (const v of Object.values(s.views)) assert.ok(v.x >= 0 && v.y >= 0 && v.x + v.w <= 760 && v.y + v.h <= 836);
  assert.ok(Math.abs(s.views.match_front.w / s.views.your_front.w - 86 / 52.3) < 1e-6);
  // awkward parts and panes: a long shaft either way up, a flat plate, a part 40 times bigger
  const odd = [[400, 8, 8], [8, 8, 400], [300, 300, 1], [2000, 1500, 1400]];
  for (const [length, width, height] of odd) for (const [w, h] of [[760, 836], [420, 700], [1100, 480], [380, 460]]) {
    const o = sheetLayout(yours, {length, width, height}, w, h);
    assert.ok(o.scale > 0);
    for (const v of [...Object.values(o.views), ...Object.values(o.solid)])
      assert.ok(v.x >= 0 && v.y >= 0 && v.w > 0 && v.x + v.w <= w + 1e-6 && v.y + v.h <= h + 1e-6, `${[length, width, height, w, h]}`);
  }
});
test('hidden edges: one line where two overlap, and dashes run on around a curve', () => {
  // a box from the front: 12 edges, 4 end-on, and the back four lie behind the front four
  const b = strokes(sharpEdges(box(4, 3, 2)), [1, 0, 0], [0, 0, 1]);
  assert.equal(b.segs.length / 6, 4);
  assert.ok(b.segs.every((v, i) => i % 3 !== 1 || v === 0));       // the near ones were kept
  const rim = strokes(sharpEdges(cylinder(32)), [1, 0, 0], [0, 1, 0]);
  const steps = [...Array(32)].map((_, i) => rim.dist[4 * i]).sort((x, y) => x - y);
  for (let i = 1; i < 32; i++) assert.ok(Math.abs(steps[i] - steps[i - 1] - 2 * Math.sin(Math.PI / 32)) < 1e-4);
});
test('a very long run does not overflow', () => {
  // a spiral of 280,000 short lines, last one first, so the whole run is found walking back
  const n = 280000, segs = new Float32Array(6 * n), p = i => { const r = .3 + .7 * i / n, a = 60 * i / n; return [r * Math.cos(a), r * Math.sin(a), 0]; };
  for (let i = 0; i < n; i++) segs.set([...p(i), ...p(i + 1)], 6 * (n - 1 - i));
  const {dist} = strokes(segs, [1, 0, 0], [0, 1, 0]);
  assert.equal(dist.length / 4, n);
  let end = 0; for (const v of dist) end = Math.max(end, v);
  assert.ok(end > 35);                                       // one run: its length, not pieces
});
