// CADFinder redesign: parts drawn with three.js. Small drawings and the two 3D panes.
// One WebGL context draws everything and is copied into plain canvases, because browsers drop
// the oldest context past about 16. Z is up, and every camera is flat (no perspective).
import * as THREE from '/vendor/three.module.js';
import { STLLoader } from '/vendor/STLLoader.js';
import { OrbitControls } from '/vendor/OrbitControls.js';
import { outline, sharpEdges } from './geometry.js';

// ---------- colours

const IVORY = {'--bg': '#f4f1e8', '--panel': '#fffdf8', '--wash': '#eae5d9', '--line': '#d3ccbb', '--soft': '#4d5c71', '--ink': '#11253f',
  '--main': '#11253f', '--on-main': '#fffdf8', '--spot': '#d9692a', '--spot-bg': '#f9e3d3', '--spot-text': '#9e3f0c', '--good': '#2f6b4a',
  '--tone0': '#fffdf8', '--tone1': '#eceae4', '--tone2': '#ddddda', '--tone3': '#c9cdd0', '--part-line': '#11253f'};

export const colour = name => getComputedStyle(document.documentElement).getPropertyValue(name).trim() || IVORY[name] || '#000';

const live = new Set();                                      // everything that must be drawn again on a new theme
/** Calls draw() after the theme changes, or after Windows takes the graphics card away for a moment. */
export const onTheme = draw => { live.add(draw); };
new MutationObserver(() => live.forEach(draw => draw())).observe(document.documentElement, {attributeFilter: ['data-theme']});

// one uniform object per colour, shared by every material, read again before each picture
const paints = {};
const paintOf = name => paints[name] ||= {value: new THREE.Color()};
const readColours = () => { for (const n in paints) paints[n].value.setStyle(colour(n), THREE.LinearSRGBColorSpace); };   // used as written

// ---------- parts

export const EDGE_LIMIT = 300000;                            // triangles; past this the edges are too many to read or draw
const KEEP = 8;
const parts = new Map();                                     // url -> promise of a part, the oldest one leaves first

async function readPart(url) {
  const r = await fetch(url);
  if (!r.ok) throw new Error(`${r.status} for ${url}`);
  const geometry = new STLLoader().parse(await r.arrayBuffer());
  const box = geometry.computeBoundingBox() || geometry.boundingBox, triangles = Math.floor((geometry.attributes.position?.count || 0) / 3);
  const diagonal = box.getSize(new THREE.Vector3()).length();
  if (!triangles || !(diagonal > 0) || !isFinite(diagonal)) throw new Error(`no shape in ${url}`);
  return {geometry, triangles};
}

/** The part as its file has it. Kept in memory and shared: do not change or dispose it. null when it cannot be read. */
export function loadPart(url) {
  let p = parts.get(url);
  parts.delete(url);
  p ||= readPart(url).catch(e => { console.warn('part not drawn:', e.message); parts.delete(url); return null; });
  parts.set(url, p);
  if (parts.size > KEEP) parts.delete(parts.keys().next().value);
  return p;
}

// ---------- materials

// The light sits just above the viewer, so a part keeps its four tones from every side.
const SHADE = `
  varying vec3 at;
  uniform vec3 tone0, tone1, tone2, tone3; uniform float alpha;
  float over(float s, float limit) { return smoothstep(limit - .015, limit + .015, s); }
  void main() {
    vec3 n = normalize(cross(dFdx(at), dFdy(at)));
    float s = dot(n, vec3(-.04, .34, .937));
    vec3 c = mix(tone3, tone2, over(s, .2)); c = mix(c, tone1, over(s, .5)); c = mix(c, tone0, over(s, .78));
    gl_FragColor = vec4(c, alpha);
  }`;

/**
 * The surface of a part. toned: false fills it with one colour, as a drawing does.
 * It is pushed back a little so that lines lying on it stay in front. .userData.alpha.value fades it in.
 */
export function surface(positions, {toned = true, fill = '--panel'} = {}) {
  const g = new THREE.BufferGeometry(), alpha = {value: 1}, tone = i => paintOf(toned ? `--tone${i}` : fill);
  g.setAttribute('position', new THREE.BufferAttribute(positions, 3));
  const m = new THREE.Mesh(g, new THREE.ShaderMaterial({
    uniforms: {tone0: tone(0), tone1: tone(1), tone2: tone(2), tone3: tone(3), alpha},
    vertexShader: 'varying vec3 at; void main() { vec4 p = modelViewMatrix * vec4(position, 1.); at = p.xyz; gl_Position = projectionMatrix * p; }',
    fragmentShader: SHADE, side: THREE.DoubleSide, transparent: true, polygonOffset: true, polygonOffsetFactor: 1, polygonOffsetUnits: 4}));
  m.frustumCulled = false; m.userData.alpha = alpha;
  return m;
}

const QUAD = new Float32Array([0, -1, 0, 1, -1, 0, 1, 1, 0, 0, -1, 0, 1, 1, 0, 0, 1, 0]);

/**
 * Lines of a real width, which WebGL has no other way to draw. segs: 6 numbers per line; width in screen px.
 * dist (from strokes() in geometry.js) is needed for dash = [on, off] in px and for drawing the lines on.
 * hidden: true draws only what the surface covers. .userData.grow.value from 0 to 1 draws them on;
 * .userData.scale.value is px per unit, for the dashes.
 */
export function lines(segs, {color = '--part-line', width = 1.3, dist = null, dash = null, hidden = false} = {}) {
  const g = new THREE.InstancedBufferGeometry(), both = new THREE.InstancedInterleavedBuffer(segs, 6);
  g.setAttribute('position', new THREE.BufferAttribute(QUAD.slice(), 3));
  g.setAttribute('a', new THREE.InterleavedBufferAttribute(both, 3, 0));
  g.setAttribute('b', new THREE.InterleavedBufferAttribute(both, 3, 3));
  g.setAttribute('d', new THREE.InstancedBufferAttribute(dist || new Float32Array(segs.length / 6 * 4), 4));
  g.instanceCount = segs.length / 6;
  const grow = {value: 1}, scale = {value: 1};
  const m = new THREE.Mesh(g, new THREE.ShaderMaterial({
    uniforms: {ink: paintOf(color), view: screen.size, ratio: screen.ratio, width: {value: width}, dash: {value: new THREE.Vector2(...(dash || [0, 0]))}, grow, scale},
    vertexShader: `
      attribute vec3 a, b; attribute vec4 d; uniform vec2 view; uniform float width, ratio; uniform vec2 dash;
      varying float run, part;
      void main() {
        vec4 p = projectionMatrix * modelViewMatrix * vec4(a, 1.), q = projectionMatrix * modelViewMatrix * vec4(b, 1.);
        vec2 s = (q.xy - p.xy) * view * .5; float l = length(s), w = l > .01 ? max(width * ratio, 1.) : 0.;
        vec2 t = l > .01 ? s / l : vec2(1., 0.), e = dash.x > 0. ? vec2(0.) : t * (position.x * 2. - 1.) * .5;
        gl_Position = mix(p, q, position.x);
        gl_Position.xy += (vec2(-t.y, t.x) * position.y + e) * w / view;
        run = mix(d.x, d.y, position.x); part = mix(d.z, d.w, position.x);
      }`,
    fragmentShader: `
      uniform vec3 ink; uniform vec2 dash; uniform float grow, scale; varying float run, part;
      void main() {
        if (part > grow || (dash.x > 0. && mod(run * scale, dash.x + dash.y) > dash.x)) discard;
        gl_FragColor = vec4(ink, 1.);
      }`,
    side: THREE.DoubleSide, transparent: true, depthWrite: false, depthFunc: hidden ? THREE.GreaterDepth : THREE.LessEqualDepth}));
  m.frustumCulled = false; m.renderOrder = hidden ? 1 : 2; Object.assign(m.userData, {grow, scale});
  return m;
}

/** Frees what a scene or group holds on the graphics card. */
export function free(object) {
  object?.traverse(o => { o.geometry?.dispose(); o.material?.dispose(); });
}

// ---------- the one renderer

const screen = {gl: null, w: 0, h: 0, size: {value: new THREE.Vector2(1, 1)}, ratio: {value: 1}};

/**
 * Draws views = [{scene, camera, x, y, w, h}] (px from the top left) into a plain canvas of width x height px.
 * Throws when there is no WebGL.
 */
export function paint(canvas, width, height, views, ratio = Math.max(1, devicePixelRatio)) {
  if (!screen.gl) {
    screen.gl = new THREE.WebGLRenderer({antialias: true, alpha: true});
    screen.gl.autoClear = false; screen.gl.sortObjects = true; screen.gl.setClearColor(0, 0);   // three starts with opaque black
    screen.gl.domElement.addEventListener('webglcontextrestored', () => live.forEach(draw => draw()));
  }
  const {gl} = screen, W = Math.max(1, Math.round(width * ratio)), H = Math.max(1, Math.round(height * ratio));
  if (W > screen.w || H > screen.h) gl.setSize(screen.w = Math.max(W, screen.w), screen.h = Math.max(H, screen.h), false);
  readColours();
  screen.ratio.value = ratio;
  gl.setScissorTest(true); gl.setScissor(0, 0, W, H); gl.clear();
  for (const v of views) {
    const x = Math.round(v.x * ratio), w = Math.round(v.w * ratio), h = Math.round(v.h * ratio), y = H - Math.round(v.y * ratio) - h;
    if (w < 1 || h < 1) continue;
    screen.size.value.set(w, h);
    gl.setViewport(x, y, w, h); gl.setScissor(x, y, w, h);
    gl.clearDepth(); gl.render(v.scene, v.camera);
  }
  if (canvas.width !== W || canvas.height !== H) { canvas.width = W; canvas.height = H; }
  const c = canvas.getContext('2d');
  c.clearRect(0, 0, W, H);
  c.drawImage(gl.domElement, 0, screen.h - H, W, H, 0, 0, W, H);
}

// ---------- one part as a solid

const AWAY = 10;                                             // the camera's distance; parts are drawn one unit long
/** turn round Z, angle down from Z. "all" looks from the front left, as in the approved screens. */
const VIEWS = {all: [-2.196, 1.142], front: [-Math.PI / 2, Math.PI / 2], side: [0, Math.PI / 2], top: [-Math.PI / 2, 1e-4]};
const eye = ([round, down]) => new THREE.Vector3(Math.sin(down) * Math.cos(round), Math.sin(down) * Math.sin(round), Math.cos(down));

const flatCamera = () => { const c = new THREE.OrthographicCamera(-1, 1, 1, -1, .1, 2 * AWAY); c.up.set(0, 0, 1); return c; };

class Solid {
  /** part from loadPart; turn = 3 rows of 3 numbers acting on column vectors, or null. */
  constructor(part, turn, {color, width}) {
    this.positions = part.geometry.attributes.position.array;
    this.style = {color, width};
    this.detailed = part.triangles <= EDGE_LIMIT;
    const box = part.geometry.boundingBox, mid = box.getCenter(new THREE.Vector3()), size = box.getSize(new THREE.Vector3());
    const t = (turn || [[1, 0, 0], [0, 1, 0], [0, 0, 1]]).map(r => r.map(Number));
    this.diagonal = size.length();
    this.group = new THREE.Group(); this.group.matrixAutoUpdate = false;
    this.group.matrix.set(...t[0], 0, ...t[1], 0, ...t[2], 0, 0, 0, 0, 1)
      .scale(new THREE.Vector3().setScalar(1 / this.diagonal)).multiply(new THREE.Matrix4().makeTranslation(-mid.x, -mid.y, -mid.z));
    this.back = new THREE.Matrix3().set(...t[0], ...t[1], ...t[2]).transpose();           // from the screen's axes to the file's
    this.corners = [0, 1, 2, 3, 4, 5, 6, 7].map(i => new THREE.Vector3(i & 1 ? box.max.x : box.min.x, i & 2 ? box.max.y : box.min.y, i & 4 ? box.max.z : box.min.z)
      .applyMatrix4(this.group.matrix));
    this.group.add(surface(this.positions));
    if (this.detailed) this.group.add(lines(sharpEdges(this.positions), this.style));
    this.scene = new THREE.Scene(); this.scene.add(this.group);
  }
  /** Curved outlines depend on where the viewer stands, so they are worked out again for each picture. */
  look(dir) {
    if (!this.detailed) return;
    if (this.curves) { this.group.remove(this.curves); free(this.curves); }
    this.curves = lines(outline(this.positions, dir.clone().applyMatrix3(this.back).toArray()), this.style);
    this.group.add(this.curves);
  }
  /** Half width and half height of the box as seen from a view. */
  extent(view) {
    const v = eye(view), right = new THREE.Vector3(-Math.sin(view[0]), Math.cos(view[0]), 0), up = v.clone().cross(right);
    return [right, up].map(d => Math.max(...this.corners.map(c => Math.abs(c.dot(d)))));
  }
  free() { free(this.scene); }
}

// ---------- small drawings

const drawn = new Map();                                     // url, size, theme -> promise of {image, diagonal}
let queue = Promise.resolve();

export function drawSmall(url, size = 160) {
  const key = `${document.documentElement.dataset.theme || ''} ${size} ${url}`;
  if (!drawn.has(key)) {
    const job = queue.then(() => new Promise(r => setTimeout(r))).then(async () => {      // let the page breathe between two
      const part = await loadPart(url);
      if (!part) return null;
      const solid = new Solid(part, null, {color: '--part-line', width: Math.min(1.4, Math.max(1, size / 100))});
      try {
        const camera = flatCamera(), v = eye(VIEWS.all), k = 1.06 * Math.max(...solid.extent(VIEWS.all));
        camera.position.copy(v).multiplyScalar(AWAY); camera.lookAt(0, 0, 0);
        camera.left = camera.bottom = -k; camera.right = camera.top = k; camera.updateProjectionMatrix();
        solid.look(v);
        const canvas = document.createElement('canvas');
        paint(canvas, size, size, [{scene: solid.scene, camera, x: 0, y: 0, w: size, h: size}], Math.max(2, devicePixelRatio));
        return {image: canvas.toDataURL(), diagonal: solid.diagonal};
      } finally { solid.free(); }
    }).catch(e => { console.warn('small drawing failed:', e.message); return null; });
    queue = job;
    drawn.set(key, job);
    job.then(r => { if (!r) drawn.delete(key); });           // a missing file may come back
  }
  return drawn.get(key);
}

// ---------- 3D panes

const NOTHING = {ok: false, triangles: 0, detailed: false};

export class Pane {
  constructor(el, {mine = false} = {}) {
    this.el = el; this.style = {color: mine ? '--spot' : '--part-line', width: 1.3};
    this.canvas = document.createElement('canvas');
    this.canvas.tabIndex = 0;
    this.canvas.setAttribute('role', 'img');
    this.canvas.setAttribute('aria-label', `${mine ? 'Your part' : 'The match'} in 3D. Arrow keys turn it, plus and minus zoom.`);
    this.canvas.style.cssText = 'position:absolute;inset:0;width:100%;height:100%;cursor:grab';
    if (getComputedStyle(el).position === 'static') el.style.position = 'relative';
    el.prepend(this.canvas);
    this.solid = this.twin = this.motion = null; this.seq = 0; this.latest = Promise.resolve(NOTHING);
    this.view = 'all'; this.k = 1;
    this.camera = flatCamera(); this.camera.position.copy(eye(VIEWS.all)).multiplyScalar(AWAY);
    this.ctl = new OrbitControls(this.camera, this.canvas);
    this.least = .4; this.ctl.minZoom = .4; this.ctl.maxZoom = 30;
    this.ctl.addEventListener('start', () => this.stop());
    this.ctl.addEventListener('change', () => this.moved());
    this.canvas.addEventListener('keydown', e => this.key(e));
    new ResizeObserver(() => { this.fit(); this.draw(); }).observe(el);
    onTheme(() => this.draw());
  }

  /** Shows a part. When a newer load overtakes this one, both answer with what the newer one shows. */
  load(url, turn = null) { return this.latest = this.show(url, turn, ++this.seq); }

  async show(url, turn, mine) {
    const part = await loadPart(url);
    if (mine !== this.seq) return this.latest;
    this.solid?.free(); this.solid = null;
    try {
      if (part) { this.solid = new Solid(part, turn, this.style); this.fit(); }
      this.draw(true);
    } catch (e) { console.warn('3D view failed:', e.message); this.solid?.free(); this.solid = null; }
    return this.solid ? {ok: true, triangles: part.triangles, detailed: this.solid.detailed} : NOTHING;
  }

  clear() {
    ++this.seq; this.latest = Promise.resolve(NOTHING);
    this.solid?.free(); this.solid = null; this.draw();
  }

  setView(name) {
    if (!VIEWS[name]) return;
    this.go(name);
    if (this.twin) this.twin.go(name);
  }

  // ---- the rest is for this file

  pose() {
    const d = this.camera.position.clone().sub(this.ctl.target).normalize();
    return [Math.hypot(d.x, d.y) < 1e-7 ? -Math.PI / 2 : Math.atan2(d.y, d.x), Math.acos(Math.min(1, Math.max(-1, d.z)))];
  }
  stand([round, down], zoom, target) {
    this.ctl.target.copy(target); this.camera.zoom = zoom;
    this.camera.position.copy(eye([round, Math.min(Math.PI - 1e-4, Math.max(1e-4, down))])).multiplyScalar(AWAY).add(target);
    this.camera.updateProjectionMatrix(); this.ctl.update(); this.moved();
  }

  go(name) {
    const from = this.pose(), to = VIEWS[name], zoom = this.camera.zoom, target = this.ctl.target.clone(), k = this.k;
    this.view = name; this.fit(); const goal = this.k;
    const turn = ((to[0] - from[0] + 3 * Math.PI) % (2 * Math.PI)) - Math.PI;                       // the short way round
    const step = p => {
      this.k = k + (goal - k) * p; this.frame();
      this.stand([from[0] + turn * p, from[1] + (to[1] - from[1]) * p], zoom + (1 - zoom) * p, target.clone().multiplyScalar(1 - p));
    };
    if (matchMedia('(prefers-reduced-motion: reduce)').matches || !this.solid) { this.motion = null; step(1); return; }
    const clock = this.canvas.animate([], {duration: 450, easing: 'cubic-bezier(.2,.8,.2,1)'});   // the browser does the easing
    const mine = this.motion = clock, next = () => {
      if (this.motion !== mine) { if (this.motion === null) { this.k = goal; this.frame(); this.draw(); } return; }
      const p = clock.effect.getComputedTiming().progress ?? 1;
      if (p >= 1 || clock.playState === 'finished') this.motion = null;
      step(this.motion ? p : 1);
      if (this.motion) requestAnimationFrame(next);
    };
    next();
  }

  key(e) {
    const step = Math.PI / 12, turn = {ArrowLeft: [-step, 0], ArrowRight: [step, 0], ArrowUp: [0, -step], ArrowDown: [0, step]}[e.key];
    const zoom = {'+': 1.2, '=': 1.2, '-': 1 / 1.2}[e.key];
    if ((!turn && !zoom) || e.ctrlKey || e.metaKey || e.altKey) return;
    e.preventDefault(); e.stopPropagation(); this.stop();
    const [r, d] = this.pose();
    this.stand(turn ? [r + turn[0], d + turn[1]] : [r, d], Math.min(30, Math.max(this.ctl.minZoom, this.camera.zoom * (zoom || 1))), this.ctl.target.clone());
  }

  /** A hand on the part ends any turning still going on, in both panes. */
  stop() { this.motion = null; if (this.twin) this.twin.motion = null; }

  /** The other pane stands where this one does. */
  moved() {
    this.draw();
    const t = this.twin;
    if (!t || t.motion || this.motion || t.following) return;
    this.following = true;
    t.camera.position.copy(this.camera.position); t.ctl.target.copy(this.ctl.target);
    t.camera.zoom = this.camera.zoom; t.camera.updateProjectionMatrix(); t.ctl.update(); t.draw();
    this.following = false;
  }

  fit() {
    const w = this.el.clientWidth, h = this.el.clientHeight;
    if (!w || !h || !this.solid) return;
    const [x, y] = this.solid.extent(VIEWS[this.view]);
    this.k = 1.14 * Math.max(y, x * h / w);
    this.least = Math.min(.4, this.k / (1.14 * .5 * Math.max(1, h / w)));      // far enough out to see it whole from any side
    this.limit(); this.frame();
  }
  /** Linked panes share their zoom, so they share the lower limit too. */
  limit() {
    const t = this.twin;
    this.ctl.minZoom = Math.min(this.least, t ? t.least : 1);
    if (t) t.ctl.minZoom = this.ctl.minZoom;
  }
  frame() {
    const a = this.el.clientWidth / this.el.clientHeight || 1, c = this.camera;
    c.top = this.k; c.bottom = -this.k; c.right = this.k * a; c.left = -c.right; c.updateProjectionMatrix();
  }

  /** Draws once in the next frame, however often it is asked. now: at once, and a failure is thrown. */
  draw(now = false) {
    if (now) { this.render(); return; }
    this.waiting ||= requestAnimationFrame(() => { this.waiting = 0; try { this.render(); } catch (e) { console.warn('3D view failed:', e.message); } });
  }
  render() {
    const w = this.el.clientWidth, h = this.el.clientHeight;
    if (!w || !h) return;
    if (!this.solid) { this.canvas.getContext('2d').clearRect(0, 0, this.canvas.width, this.canvas.height); return; }
    this.solid.look(this.camera.position.clone().sub(this.ctl.target).normalize());
    paint(this.canvas, w, h, [{scene: this.solid.scene, camera: this.camera, x: 0, y: 0, w, h}]);
  }
}

export function linkPanes(a, b, on = true) {
  a.twin = on ? b : null; b.twin = on ? a : null;
  if (on && b.view !== a.view) { b.view = a.view; b.fit(); }
  a.limit(); b.limit();
  if (on) a.moved();
}
