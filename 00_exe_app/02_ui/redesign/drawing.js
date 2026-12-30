// CADFinder redesign: the dimensioned drawing. Both parts, each from the top, front and side and in 3D, at one scale.
// Every view lies side by side in one flat scene measured in screen px, so the lines and the SVG dimensions on top
// share the same coordinates. No view overlaps another, so one camera and one depth map serve the whole sheet.
import * as THREE from '/vendor/three.module.js';
import { outline, sharpEdges, sheetLayout, sizeFormat, strokes } from './geometry.js';
import { EDGE_LIMIT, free, lines, loadPart, onTheme, paint, surface } from './viewer.js';

const DRAW_ON = {duration: 1100, easing: 'cubic-bezier(.65,0,.2,1)'};
const INK = 1.5, THIN = .9, DASH = [3.6, 2.4], ARROW = 8;    // px

// right and up on the sheet, in part axes (Z up). Third angle: the side view is seen from the right.
const FROM = [-.532, -.737, .415];                           // the same corner the 3D pane starts from
const unit = v => { const l = Math.hypot(...v); return v.map(c => c / l); };
const cross = (a, b) => [a[1] * b[2] - a[2] * b[1], a[2] * b[0] - a[0] * b[2], a[0] * b[1] - a[1] * b[0]];
const ASIDE = unit(cross([0, 0, 1], FROM));
const AXES = {
  top: [[1, 0, 0], [0, 1, 0]],
  front: [[1, 0, 0], [0, 0, 1]],
  side: [[0, 1, 0], [0, 0, 1]],
  solid: [ASIDE, unit(cross(FROM, ASIDE))],
};
const FLAT = ['top', 'front', 'side'], STAY = [[1, 0, 0], [0, 1, 0], [0, 0, 1]];

const breathe = () => new Promise(r => setTimeout(r));       // lets the window answer between heavy steps
const seen = new Set();                                      // matches already drawn on once
let sheet = null, calls = 0;

// ---------- one part, seen four ways

class Part {
  constructor(key, source, turn, mine) {
    Object.assign(this, {key, mine, views: {}, outlined: source.triangles <= EDGE_LIMIT});
    this.points = source.geometry.attributes.position.array;
    const back = v => [0, 1, 2].map(c => turn[0][c] * v[0] + turn[1][c] * v[1] + turn[2][c] * v[2]);
    for (const [name, axes] of Object.entries(AXES)) {
      const [right, up] = axes.map(back), group = new THREE.Group();         // the viewer is turned, not the part
      group.matrixAutoUpdate = false;
      this.views[name] = {right, up, to: cross(right, up), group};
    }
  }

  async build() {
    const p = this.points, color = this.mine ? '--spot' : '--part-line';
    for (const [name, v] of Object.entries(this.views)) {
      this.measure(v);
      v.group.add(surface(p, {toned: name === 'solid' || !this.outlined}));
      if (!this.outlined) continue;
      await breathe();
      const sharp = sharpEdges(p), curved = outline(p, v.to), all = new Float32Array(sharp.length + curved.length);
      all.set(sharp); all.set(curved, sharp.length);
      const {segs, dist} = strokes(all, v.right, v.up);
      if (!segs.length) continue;
      v.ink = [lines(segs, {color, dist, width: name === 'solid' ? 1.2 : INK})];
      if (name !== 'solid') v.ink.push(lines(segs, {color, dist, width: THIN, dash: DASH, hidden: true}));
      v.group.add(...v.ink);
      v.run = 0;                                             // length of all lines together, as seen
      for (let i = 0; i < dist.length; i += 4) v.run += Math.abs(dist[i + 1] - dist[i]);
    }
    return this;
  }

  measure(v) {                                               // the box around the part as this view sees it, in part units
    const p = this.points, d = [v.right, v.up, v.to], low = Array(3).fill(Infinity), high = Array(3).fill(-Infinity);
    for (let i = 0; i < p.length; i += 3) for (let k = 0; k < 3; k++) {
      const c = p[i] * d[k][0] + p[i + 1] * d[k][1] + p[i + 2] * d[k][2];
      if (c < low[k]) low[k] = c;
      if (c > high[k]) high[k] = c;
    }
    v.size = high.map((c, k) => c - low[k]);
    v.middle = high.map((c, k) => (c + low[k]) / 2);
  }

  /** Put one view on the sheet: its middle at x, y (px, y up), zoom px per part unit. */
  place(name, x, y, zoom) {
    const {right, up, to, group, size, middle, run, ink = []} = this.views[name], at = [x, y, 0];
    group.matrix.set(...[right, up, to].flatMap((d, k) => [...d.map(c => c * zoom), at[k] - middle[k] * zoom]), 0, 0, 0, 1);
    group.matrixWorldNeedsUpdate = true;
    for (const l of ink) l.userData.scale.value = zoom;
    if (name === 'solid') return;
    // Half of a line on a rounded edge falls on the round itself, which rises above the line there. So steep surfaces are
    // pushed back, and the lines come forward by a px at most, less on a part so thin that its far side would show.
    group.children[0].material.polygonOffsetFactor = 3 * Math.max(1, devicePixelRatio);
    for (const l of ink) l.position.set(...to).multiplyScalar(Math.min(1 / zoom, .05 * size[2]));
    // fine teeth and lettering would run together into a blot, so crowded views get thinner lines
    if (ink[0]) ink[0].material.uniforms.width.value = INK * Math.min(1, Math.max(.6, .25 * size[0] * size[1] * zoom / (run * INK)));
  }

  grow(t) {
    for (const {group, ink = []} of Object.values(this.views)) {
      group.children[0].userData.alpha.value = THREE.MathUtils.smoothstep(t, .35, 1);
      for (const l of ink) l.userData.grow.value = t;
    }
  }
  free() { for (const v of Object.values(this.views)) free(v.group); }
}

// ---------- dimensions

function draw(parent, tag, set, text) {
  const e = parent.appendChild(document.createElementNS('http://www.w3.org/2000/svg', tag));
  for (const [k, v] of Object.entries(set)) e.setAttribute(k, v);
  if (text !== undefined) e.textContent = text;
  return e;
}

/**
 * One dimension, from and to being its two ends along the line. edge is where the view stops and out (1 or -1)
 * points away from it. upright: the line stands beside the view. When the text does not fit between the arrows,
 * the arrows move outside and the text goes beyond the line, at least `clear` px from the view.
 */
function dimension(svg, upright, from, to, edge, out, value, clear = 14) {
  const g = draw(svg, 'g', {class: 'dwg-dim'}), text = draw(g, 'text', {'text-anchor': 'middle'}, value);
  const wide = text.getComputedTextLength(), room = (upright ? 15 : wide) + 10, inside = to - from >= room + 2 * ARROW + 8;
  const at = edge + out * (inside && upright ? Math.max(24, wide / 2 + 6) : inside ? 22 : Math.max(14, clear)), mid = (from + to) / 2;
  const xy = (along, across) => upright ? `${across} ${along}` : `${along} ${across}`;
  let rules = '', heads = '';
  for (const end of [from, to]) rules += `M${xy(end, edge + out * 4)}L${xy(end, at + out * 5)}`;
  if (inside) rules += `M${xy(from, at)}L${xy(mid - room / 2, at)}M${xy(mid + room / 2, at)}L${xy(to, at)}`;
  else rules += `M${xy(from - 2 * ARROW, at)}L${xy(to + 2 * ARROW, at)}`;
  for (const [end, way] of [[from, inside ? 1 : -1], [to, inside ? -1 : 1]])
    heads += `M${xy(end, at)}L${xy(end + way * ARROW, at - 2.6)}L${xy(end + way * ARROW, at + 2.6)}Z`;
  draw(g, 'path', {d: rules, class: 'dwg-rule'});
  draw(g, 'path', {d: heads, class: 'dwg-tip'});
  const beyond = inside ? 0 : out * (upright ? wide / 2 + 8 : 17);
  text.setAttribute('x', upright ? at + beyond : mid);
  text.setAttribute('y', (upright ? mid : at + beyond) + 5);
}

// ---------- the sheet

// Below the smallest size there is no room for the dimensions, so the pane scrolls instead. The sheet is opaque and lies
// over the 3D panes and their titles, because its own titles and rule stand where the layout puts them.
const STYLE = `
.dwg { position: relative; z-index: 2; background: var(--bg, #f4f1e8); width: 100%; height: 100%; min-width: 380px; min-height: 460px; overflow: hidden; }
.dwg canvas, .dwg svg { position: absolute; inset: 0; width: 100%; height: 100%; display: block; }
.dwg text { font: 12px/1 var(--body, "Segoe UI", sans-serif); fill: var(--soft, #4d5c71); }
.dwg .dwg-dim text { font: 600 15px/1 var(--head, Bahnschrift, sans-serif); font-stretch: 87.5%; fill: var(--ink, #11253f); }
.dwg .dwg-rule { fill: none; stroke: var(--ink, #11253f); stroke-width: .9; }
.dwg .dwg-tip { fill: var(--ink, #11253f); }
.dwg .dwg-split { stroke: var(--line, #d3ccbb); }
.dwg .dwg-who { position: absolute; font: 12px/17px var(--body, "Segoe UI", sans-serif); color: var(--soft, #4d5c71); }
.dwg .dwg-who > * { display: block; overflow: hidden; text-overflow: ellipsis; white-space: nowrap; }
.dwg .dwg-who b { font: 600 18px/24px var(--head, Bahnschrift, sans-serif); font-stretch: 87.5%; color: var(--ink, #11253f); }
.dwg .dwg-who.dwg-yours b { color: var(--spot-text, #9e3f0c); }`;

class Sheet {
  constructor() {
    this.scene = new THREE.Scene();
    this.camera = new THREE.OrthographicCamera();
    this.parts = [];
    this.root = document.createElement('div');
    this.root.className = 'dwg';
    this.root.innerHTML = `<style>${STYLE}</style><canvas></canvas>`;
    this.canvas = this.root.querySelector('canvas');
    this.svg = draw(this.root, 'svg', {role: 'img'});
    this.who = ['dwg-who dwg-yours', 'dwg-who'].map(name => {
      const d = document.createElement('div');
      d.className = name;
      return this.root.appendChild(d);
    });
    new ResizeObserver(() => this.root.isConnected ? this.layout() : this.empty()).observe(this.root);
    onTheme(() => this.render());
  }

  show(parts, pair, names) {
    Object.assign(this, {parts, pair});
    this.root.style.visibility = '';
    for (const p of parts) for (const v of Object.values(p.views)) this.scene.add(v.group);
    [names.your || ['Your part'], names.match || ['Match']].forEach((texts, i) =>
      this.who[i].replaceChildren(...texts.filter(Boolean).map((text, k) => {
        const e = document.createElement(k ? 'span' : 'b');
        e.textContent = e.title = text;
        return e;
      })));
    this.layout();
  }

  layout() {
    const w = this.root.clientWidth, h = this.root.clientHeight;
    if (!w || !h || this.parts.length < 2) return;              // hidden for now: drawn when it gets a size
    const sizes = [this.pair.yours, this.pair.match], s = sheetLayout(...sizes, w, h), keys = ['your', 'match'], {show} = sizeFormat(...sizes);
    this.svg.replaceChildren();
    this.svg.setAttribute('aria-label', 'Top, front and side drawings. ' + sizes.map((p, i) => `${i ? 'The match' : 'Your part'}: ` +
      `${show(p.length)} long, ${show(p.width)} wide, ${show(p.height)} high.`).join(' '));
    if (s.line) draw(this.svg, 'path', {class: 'dwg-split', d: `M${s.line[0]} ${s.line[1]}L${s.line[2]} ${s.line[3]}`});

    const note = this.parts.map(p => p.outlined ? 0 : 20);   // room for a line of text over the 3D view
    const small = Math.min(s.scale, ...keys.map((k, i) => {  // the 3D views share one scale too
      const [a, b] = this.parts[i].views.solid.size;
      return Math.min((s.solid[k].w - 4) / a, (s.solid[k].h - note[i] - 4) / b);
    }));
    let deep = 1;
    keys.forEach((k, i) => {
      const part = this.parts[i], area = s.solid[k], [top, front, side] = FLAT.map(name => s.views[`${k}_${name}`]);
      deep = Math.max(deep, Math.hypot(...part.views.top.size) * s.scale);
      [top, front, side].forEach((v, n) => {
        part.place(FLAT[n], v.x + v.w / 2, h - v.y - v.h / 2, s.scale);
        draw(this.svg, 'text', {x: v.x, y: v.y - 7}, ['Top', 'Front', 'Side'][n]);
      });
      part.place('solid', area.x + 2 + part.views.solid.size[0] * small / 2, h - area.y - (area.h + note[i]) / 2, small);
      if (note[i]) draw(this.svg, 'text', {x: area.x, y: area.y + 12}, 'Too detailed to outline');
      dimension(this.svg, true, top.y, top.y + top.h, top.x, -1, show(sizes[i].width));
      dimension(this.svg, false, front.x, front.x + front.w, front.y + front.h, 1, show(sizes[i].length));
      dimension(this.svg, true, side.y, side.y + side.h, side.x + side.w, 1, show(sizes[i].height), 32 - side.w);        // past the word Side
      const t = s.titles[k], beside = top.x - t.x - 62;
      Object.assign(this.who[i].style, {left: `${t.x}px`, top: `${t.y}px`, width: `${beside > 100 ? beside : Math.min(300, w - t.x - 8)}px`});
    });
    Object.assign(this.camera, {left: 0, right: w, bottom: 0, top: h, near: -deep, far: deep});
    this.camera.updateProjectionMatrix();
    this.render();
  }

  render() {
    const w = this.root.clientWidth, h = this.root.clientHeight;
    if (w && h) paint(this.canvas, w, h, [{scene: this.scene, camera: this.camera, x: 0, y: 0, w, h}]);
  }
  grow(t) { this.parts.forEach(p => p.grow(t)); this.render(); }

  /** Lines draw themselves, the faces fill in, then the dimensions appear. */
  drawOn() {
    const a = this.anim = this.svg.animate([{opacity: 0}, {opacity: 0, offset: .65}, {opacity: 1}], DRAW_ON);
    const step = () => {
      if (this.anim !== a) return;
      const t = a.effect.getComputedTiming().progress;       // eased by the browser; null once it is over
      this.grow(t ?? 1);
      if (t !== null) requestAnimationFrame(step);
    };
    step();
  }
  still() { this.anim?.cancel(); this.anim = null; }

  /** Blank, with the graphics memory given back, except for the parts to keep. */
  empty(keep = []) {
    this.still();
    this.root.style.visibility = 'hidden';                   // so that a message underneath can be read
    this.scene.clear();
    for (const p of this.parts) if (!keep.includes(p)) p.free();
    this.parts = keep; this.shown = null;
    this.svg.replaceChildren();
    this.who.forEach(d => d.replaceChildren());
    this.render();
  }
}

/**
 * Draw both parts into el. pair is the /api/pair reply; its turn applies to the match only.
 * names, if given, are the titles: {your: [title, file name], match: [title, file name]}.
 * ok is false when a file cannot be read, and also (with stale: true) when a newer call has taken over.
 */
export async function drawSheet(el, queryUrl, matchUrl, pair, names = {}) {
  const mine = ++calls, late = () => mine !== calls, stale = {ok: false, stale: true}, made = [], parts = [];
  const want = [[queryUrl, STAY], [matchUrl, pair.aligned ? pair.turn : STAY]];
  const key = want.map(([url, turn], i) => `${i}|${url}|${turn}`), both = key.join('|');
  const drop = () => made.filter(p => !sheet?.parts.includes(p)).forEach(p => p.free());
  try {
    sheet ??= new Sheet();
    if (sheet.root.parentNode !== el) { el.replaceChildren(sheet.root); el.style.overflow = 'auto'; }
    if (sheet.shown !== both) sheet.empty(sheet.parts.filter(p => key.includes(p.key)));     // never an old match beside a new table
    const sources = await Promise.all(want.map(w => loadPart(w[0])));
    if (!late() && sources.every(Boolean)) for (const i of [0, 1]) {
      let part = sheet.parts.find(p => p.key === key[i]);
      if (!part) { made.push(part = new Part(key[i], sources[i], want[i][1], !i)); await part.build(); }
      if (late()) break;
      parts.push(part);
    }
    if (late() || parts.length < 2) { drop(); return late() ? stale : {ok: false}; }
    sheet.still();
    parts.forEach(p => p.grow(1));
    sheet.show(parts, pair, names);
    sheet.shown = both;
    if (!seen.has(both) && !matchMedia('(prefers-reduced-motion: reduce)').matches) sheet.drawOn();
    seen.add(both);
    return {ok: true};
  } catch (e) {
    console.warn('The drawing could not be made:', e.message);
    drop();
    return late() ? stale : {ok: false};
  }
}
