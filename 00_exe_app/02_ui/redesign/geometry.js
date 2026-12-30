// CADFinder redesign: pure functions. No DOM, no three.js, so node can test them.
// Meshes come in as STLLoader gives them: 9 numbers per triangle, no index.

// ---------- words and numbers

export function buildSeconds(nParts, msPerPart, passMs, workers, isFast) {
  return nParts * (msPerPart + (isFast ? 0 : passMs)) / 1000 / workers;      // Fast is measured first, in a pass of its own
}

export function roughTime(seconds) {
  if (seconds < 57.5) return `${Math.max(5, 5 * Math.round(seconds / 5))} seconds`;
  const say = (n, unit) => {
    const r = n < 3 ? Math.round(n * 2) / 2 : Math.round(n);
    return `${Math.floor(r)}${r % 1 ? '½' : ''} ${unit}${r === 1 ? '' : 's'}`;
  };
  return seconds < 59.5 * 60 ? say(seconds / 60, 'minute') : say(seconds / 3600, 'hour');
}

export function levelBars(job, order) {
  const ready = job.ready || [], share = job.total ? Math.min(1, job.done / job.total) : 0;
  return order.slice(0, order.indexOf(job.level) + 1).map(level => {
    if (ready.includes(level)) return {level, fraction: 1, state: 'ready'};
    // the Fast pass fills Fast alone; the pass after it measures for every other level at once
    const running = job.pass === level || (job.pass && job.pass !== 'fast');
    return {level, fraction: running ? share : 0, state: running ? 'running' : 'waiting'};
  });
}

export function groupHits(hits) {
  return {same: hits.filter(h => h.same), similar: hits.filter(h => !h.same)};
}

export function rowLabel(hit, hits) {
  const folders = h => String(h.id).split(/[\\/]/).slice(0, -1);
  const twins = hits.filter(h => h !== hit && h.name === hit.name).map(folders), own = folders(hit);
  if (!twins.length || !own.length) return {name: hit.name, folder: null};
  let n = 1;                                                 // as many folders as it takes to tell the rows apart
  const tail = f => f.slice(-n).join('/');
  while (n < own.length && twins.some(f => tail(f) === tail(own))) n++;
  return {name: hit.name, folder: tail(own)};
}

export function sizeNote(ratio) {
  if (!(ratio > 0) || !isFinite(ratio)) return '';
  if (Math.abs(ratio - 1) < .005) return 'Same size';
  if (ratio >= .95 && ratio < 1.05) return ratio > 1 ? 'Slightly bigger' : 'Slightly smaller';
  if (ratio > 1) return `${ratio < 9.95 ? ratio.toFixed(1) : Math.round(ratio)}× bigger`;
  return `${Number(ratio.toPrecision(2))}× the size`;
}

/** Writes and compares the sizes of a pair. STL has no units, so small numbers (metres, inches) get more decimals. */
export function sizeFormat(...parts) {
  const top = Math.max(...parts.flatMap(p => [p.length, p.width, p.height]));
  const n = top > 0 ? Math.min(9, Math.max(1, 2 - Math.floor(Math.log10(top)))) : 1;
  return {show: v => v.toFixed(n), same: d => Math.abs(d) < .5 * 10 ** -n};
}

/** latest(promise) says whether a newer one was asked for meanwhile. A stale failure is not an error. */
export function newest() {
  let last = 0;
  return async promise => {
    const mine = ++last;
    try { const value = await promise; return {stale: mine !== last, value}; }
    catch (e) { if (mine === last) throw e; return {stale: true, value: undefined}; }
  };
}

// ---------- edges

const GRID = 1e5;                                            // corners closer than 1e-5 of the part are one corner
const COS_SHARP = Math.cos(Math.PI / 6);
const known = new WeakMap();                                 // positions -> edges, since every view asks again

/** Every edge once: its two ends, and the normals on both sides if the surface is smooth there. */
function edgesOf(p) {
  let e = known.get(p);
  if (e) return e;
  const low = [Infinity, Infinity, Infinity], high = [-Infinity, -Infinity, -Infinity];
  for (let i = 0; i < p.length; i++) { const k = i % 3; if (p[i] < low[k]) low[k] = p[i]; if (p[i] > high[k]) high[k] = p[i]; }
  const step = Math.hypot(high[0] - low[0], high[1] - low[1], high[2] - low[2]) / GRID || 1;
  const nv = p.length / 3, id = new Uint32Array(nv), seen = new Map();
  for (let v = 0; v < nv; v++) {
    let key = 0;
    for (let k = 0; k < 3; k++) key = key * 131072 + Math.round((p[3 * v + k] - low[k]) / step);    // 3 x 17 bits
    const old = seen.get(key);
    if (old === undefined) seen.set(key, v);
    id[v] = old ?? v;
  }
  const normal = t => {
    const o = 9 * t, ax = p[o + 3] - p[o], ay = p[o + 4] - p[o + 1], az = p[o + 5] - p[o + 2];
    const bx = p[o + 6] - p[o], by = p[o + 7] - p[o + 1], bz = p[o + 8] - p[o + 2];
    const x = ay * bz - az * by, y = az * bx - ax * bz, z = ax * by - ay * bx, l = Math.hypot(x, y, z);
    return l ? [x / l, y / l, z / l] : null;
  };
  const open = new Map(), sharp = [], smooth = [], sides = [];
  const put = (list, a, b) => list.push(p[3 * a], p[3 * a + 1], p[3 * a + 2], p[3 * b], p[3 * b + 1], p[3 * b + 2]);
  for (let t = 0; t < nv / 3; t++) {
    const n = normal(t), c = [id[3 * t], id[3 * t + 1], id[3 * t + 2]];
    if (c[0] === c[1] || c[1] === c[2] || c[2] === c[0]) continue;
    for (let k = 0; k < 3; k++) {
      const a = c[k], b = c[(k + 1) % 3], key = Math.min(a, b) * nv + Math.max(a, b), other = open.get(key);
      if (!other) { open.set(key, {a, b, n}); continue; }
      open.delete(key);
      if (!n || !other.n) continue;                          // a triangle with no area has no angle to judge
      const flip = other.a === a ? -1 : 1;                   // same direction twice: one of the two is wound backwards
      const m = [n[0] * flip, n[1] * flip, n[2] * flip], cos = m[0] * other.n[0] + m[1] * other.n[1] + m[2] * other.n[2];
      if (cos <= COS_SHARP) put(sharp, a, b);
      else if (cos < 1 - 1e-9) { put(smooth, a, b); sides.push(...other.n, ...m); }
    }
  }
  for (const {a, b, n} of open.values()) if (n) put(sharp, a, b);        // the rim of a mesh that is not closed
  e = {sharp: new Float32Array(sharp), smooth: new Float32Array(smooth), sides: new Float32Array(sides)};
  known.set(p, e);
  return e;
}

/** Edges where the surface bends 30 degrees or more, and open rims. 6 numbers per line. */
export const sharpEdges = positions => edgesOf(positions).sharp;

/** Lines where a curved surface turns away from a viewer looking along dir. 6 numbers per line. */
export function outline(positions, dir) {
  const {smooth, sides} = edgesOf(positions), out = [], l = Math.hypot(...dir);
  const front = i => (sides[i] * dir[0] + sides[i + 1] * dir[1] + sides[i + 2] * dir[2]) / l > 1e-4;
  for (let i = 0; i < sides.length; i += 6)
    if (front(i) !== front(i + 3)) for (let k = 0; k < 6; k++) out.push(smooth[i + k]);
  return new Float32Array(out);
}

/**
 * Lines as one flat view draws them. right and up are the view's axes; right x up points at the viewer.
 * Drops lines seen end-on, keeps the nearest where several fall on each other, and joins the rest into runs
 * so that dashes carry on around a curve and match along a straight line.
 * dist holds, per line: distance at both ends, then the share of the run done at both ends.
 */
export function strokes(segs, right, up) {
  const n = segs.length / 6;
  const dir = [right[1] * up[2] - right[2] * up[1], right[2] * up[0] - right[0] * up[2], right[0] * up[1] - right[1] * up[0]];
  const dot = (i, d) => segs[i] * d[0] + segs[i + 1] * d[1] + segs[i + 2] * d[2];
  const flat = new Float64Array(4 * n), near = new Float64Array(n);
  let size = 0;
  for (let i = 0; i < n; i++) {
    flat[4 * i] = dot(6 * i, right); flat[4 * i + 1] = dot(6 * i, up);
    flat[4 * i + 2] = dot(6 * i + 3, right); flat[4 * i + 3] = dot(6 * i + 3, up);
    near[i] = dot(6 * i, dir) + dot(6 * i + 3, dir);
    for (let k = 0; k < 4; k++) size = Math.max(size, Math.abs(flat[4 * i + k]));
  }
  const cell = 4 * size / GRID || 1, grid = v => Math.round(v / cell) + 65536;
  const corner = (i, end) => grid(flat[4 * i + 2 * end]) * 131072 + grid(flat[4 * i + 2 * end + 1]);
  const best = new Map();
  for (let i = 0; i < n; i++) {
    const a = corner(i, 0), b = corner(i, 1);
    if (a === b) continue;
    const key = a < b ? `${a},${b}` : `${b},${a}`, old = best.get(key);
    if (old === undefined || near[i] > near[old]) best.set(key, i);
  }
  const keep = [...best.values()], at = new Map(), used = new Uint8Array(n);
  for (const i of keep) for (const e of [0, 1]) {
    const c = corner(i, e), l = at.get(c);
    if (l) l.push(2 * i + e); else at.set(c, [2 * i + e]);
  }
  const way = (i, from) => {                                 // unit direction, leaving from the given end
    const s = from ? -1 : 1, x = s * (flat[4 * i + 2] - flat[4 * i]), y = s * (flat[4 * i + 3] - flat[4 * i + 1]), l = Math.hypot(x, y);
    return [x / l, y / l, l];
  };
  const next = (i, from) => {                                // the unused line that carries on most nearly straight
    const [x, y] = way(i, from); let pick = -1, most = Math.cos(Math.PI * 40 / 180);
    for (const h of at.get(corner(i, 1 - from))) {
      if (used[h >> 1]) continue;
      const w = way(h >> 1, h & 1), c = x * w[0] + y * w[1];
      if (c > most) { most = c; pick = h; }
    }
    return pick;
  };
  const out = new Float32Array(6 * keep.length), dist = new Float32Array(4 * keep.length);
  let o = 0;
  for (const first of keep) {
    if (used[first]) continue;
    used[first] = 1;
    const back = [], ahead = [2 * first];                     // 2 x line + the end it is entered from
    for (let h = 2 * first + 1; (h = next(h >> 1, h & 1)) >= 0;) { used[h >> 1] = 1; back.push(h ^ 1); }
    for (let h = 2 * first; (h = next(h >> 1, h & 1)) >= 0;) { used[h >> 1] = 1; ahead.push(h); }
    const run = back.reverse().concat(ahead);
    const [x, y] = way(run[0] >> 1, run[0] & 1), s = x > 1e-6 || (Math.abs(x) <= 1e-6 && y > 0) ? 1 : -1;
    const c = 4 * (run[0] >> 1) + 2 * (run[0] & 1), start = flat[c] * x + flat[c + 1] * y;
    const total = run.reduce((t, h) => t + way(h >> 1, h & 1)[2], 0);
    let done = 0;
    for (const h of run) {
      const i = h >> 1, e = h & 1, l = way(i, e)[2];
      out.set(segs.subarray(6 * i, 6 * i + 6), 6 * o);
      dist[4 * o + e] = s * (start + done); dist[4 * o + 1 - e] = s * (start + done + l);
      dist[4 * o + 2 + e] = done / total; dist[4 * o + 3 - e] = (done + l) / total;
      done += l; o++;
    }
  }
  return {segs: out, dist};
}

// ---------- the sheet

/** Room around the views, in px. DIM is what a dimension needs beside a view, BELOW what it needs under one. */
const EDGE = 16, TITLE = 132, HEAD = 44, DIM = 62, BELOW = 40, LABEL = 20, GAP = 40, SOLID = [110, 84];

/**
 * Where everything goes: per part the top view, the front view under it, the side view (from the right)
 * beside the front, and the 3D view in the free corner. Both parts share one scale (px per unit).
 * Beside scale and views: solid (the two 3D areas), titles (top left corner of each) and line (the rule between).
 */
export function sheetLayout(yours, match, width, height) {
  const parts = [yours, match].map(p => [p.length, p.width, p.height]);
  const need = (p, s, o) => {
    const row = Math.max(p[1] * s, SOLID[1]);
    return {row, w: (o.head ? 0 : TITLE) + DIM + p[0] * s + GAP + Math.max(p[1] * s + DIM, SOLID[0]),
      h: (o.head ? HEAD : 0) + LABEL + row + LABEL + 8 + p[2] * s + BELOW};
  };
  const solve = o => {
    const w = (width - 2 * EDGE - (o.beside ? 2 * EDGE : 0)) / (o.beside ? 2 : 1), h = height - 2 * EDGE - (o.beside ? 0 : 2 * EDGE);
    const fits = s => {
      const n = parts.map(p => need(p, s, o));
      return n.every(k => k.w <= w) && (o.beside ? n.every(k => k.h <= h) : n[0].h + n[1].h <= h);
    };
    let low = 0, high = 4 * Math.max(width, height) / Math.max(...parts.flat());
    for (let i = 0; i < 50; i++) { const mid = (low + high) / 2; if (fits(mid)) low = mid; else high = mid; }
    return {...o, w, h, scale: low};
  };
  // the title beside and one part above the other, unless another arrangement draws clearly larger
  const best = [[false, false], [true, false], [false, true], [true, true]].map(([head, beside]) => solve({head, beside}))
    .reduce((a, b) => b.scale > 1.15 * a.scale ? b : a);
  const s = best.scale, n = parts.map(p => need(p, s, best)), views = {}, solid = {}, titles = {};
  const spareX = best.w - Math.max(n[0].w, n[1].w), spareY = best.h - (best.beside ? Math.max(n[0].h, n[1].h) : n[0].h + n[1].h);
  let line = null;
  ['your', 'match'].forEach((key, i) => {
    const [l, w, h] = parts[i].map(v => v * s);
    const left = EDGE + (best.beside && i ? best.w + 2 * EDGE : 0);
    const above = best.beside ? EDGE + spareY / 2 : EDGE + spareY / 4 + (i ? n[0].h + spareY / 2 + 2 * EDGE : 0);
    if (i) line = best.beside ? [left - EDGE, EDGE, left - EDGE, height - EDGE]
      : [EDGE, above - spareY / 4 - EDGE, width - EDGE, above - spareY / 4 - EDGE];
    const x = left + (best.head ? 0 : TITLE) + DIM + spareX / 2, y = above + (best.head ? HEAD : 0) + LABEL;
    const side = x + l + GAP, low = y + n[i].row + LABEL + 8;
    titles[key] = {x: left, y: above};
    views[`${key}_top`] = {x, y: y + n[i].row - w, w: l, h: w};
    views[`${key}_front`] = {x, y: low, w: l, h};
    views[`${key}_side`] = {x: side, y: low, w, h};
    solid[key] = {x: side, y: y - LABEL + 4, w: Math.max(SOLID[0], Math.min(left + best.w - side, 1.4 * w + DIM)), h: n[i].row + LABEL - 12};
  });
  return {scale: s, views, solid, titles, line};
}
