// CADFinder UI: databases, 4-level cache builds, single / batch search with reasons, history.
import * as THREE from './vendor/three.module.js';
import { STLLoader } from './vendor/STLLoader.js';
import { OrbitControls } from './vendor/OrbitControls.js';

const $ = id => document.getElementById(id);
const esc = s => String(s ?? '').replace(/[&<>"']/g, c => ({'&': '&amp;', '<': '&lt;', '>': '&gt;', '"': '&quot;', "'": '&#39;'}[c]));
const pct = s => `${Math.round(Math.max(0, s) * 100)}%`;
const LEVEL_NAMES = {fast: 'Fast', balanced: 'Balanced', high: 'High', maximum: 'Maximum'};
const api = (u, o = {}) => {
  if (o.json !== undefined) o = {...o, method: o.method || 'POST', body: JSON.stringify(o.json), headers: {'Content-Type': 'application/json'}};
  return fetch(u, o).then(async r => { const j = await r.json().catch(() => ({})); if (!r.ok) throw new Error(j.error || r.statusText); return j; });
};
let toastT;
function toast(t) { const el = $('toast'); el.textContent = t; el.classList.add('on'); clearTimeout(toastT); toastT = setTimeout(() => el.classList.remove('on'), 3200); }
const fmtSize = b => b < 1048576 ? `${Math.max(1, Math.round(b / 1024))} KB` : `${(b / 1048576).toFixed(1)} MB`;

// ---------- theme: Paper (logo navy-on-cream) / Navy (logo's own cream-on-navy, inverted).
// Same two colours as logo.png / logo_light.png; switching just picks which one is the page.
const THEME_KEY = 'cadfinder-theme';
const themeListeners = [];                 // things that hold a colour read once at load (the 3-D viewer edges)
function onThemeChange(fn) { themeListeners.push(fn); }
function cssVar(name) { return getComputedStyle(document.documentElement).getPropertyValue(name).trim(); }
function applyTheme(theme, persist = true) {
  const dark = theme === 'dark';
  document.documentElement.dataset.theme = dark ? 'dark' : '';
  document.querySelectorAll('.logo-mark').forEach(img => { img.src = dark ? 'logo_light.png' : 'logo.png'; });
  const btn = $('themeToggle');
  if (btn) { btn.setAttribute('aria-pressed', dark); btn.setAttribute('aria-checked', dark); btn.setAttribute('aria-label', `Switch to the ${dark ? 'Paper' : 'Navy'} theme`); }
  const label = $('themeLabel');
  if (label) label.textContent = dark ? 'Navy theme' : 'Paper theme';
  if (persist) localStorage.setItem(THEME_KEY, theme);
  themeListeners.forEach(fn => fn(dark));
}
$('themeToggle')?.addEventListener('click', () => applyTheme(document.documentElement.dataset.theme === 'dark' ? 'paper' : 'dark'));
applyTheme(document.documentElement.dataset.theme === 'dark' ? 'dark' : 'paper', false);   // sync controls + logos to the pre-paint script's choice

// ---------- state
let INFO = null, ST = null, DBS = {databases: [], active: null, recent: []}, CUR = null, qFile = null, bFiles = [], BATCH = null, lastJob = null;
const label = n => INFO?.descriptors[n]?.label || n;
const whyShort = h => `${h.exact_match ? '<span class="tag good">Same file</span> ' : ''}Matches on ${h.top_descriptors.map(n => esc(label(n))).join(', ')}`;

// ---------- routing
const PAGES = ['home', 'database', 'search', 'batch', 'history', 'guide', 'contact'];
function go(p) {
  if (!PAGES.includes(p)) p = 'home';
  document.querySelectorAll('section[data-page]').forEach(s => s.classList.toggle('on', s.dataset.page === p));
  document.querySelectorAll('[data-nav]').forEach(a => a.dataset.nav === p ? a.setAttribute('aria-current', 'page') : a.removeAttribute('aria-current'));
  if (p === 'guide') renderDeck();
  if (p === 'history') loadHistory();
  if (p === 'batch') loadBatch();
  if (p === 'search') { VQ.resize(); VM.resize(); }
}
window.addEventListener('hashchange', () => go(location.hash.slice(1)));

// ---------- 3-D viewer
class Viewer {
  constructor(el) {
    this.el = el;
    this.r = new THREE.WebGLRenderer({antialias: true, alpha: true});
    this.r.setPixelRatio(devicePixelRatio);
    el.prepend(this.r.domElement);
    this.scene = new THREE.Scene();
    // orthographic: CAD parts keep parallel edges parallel and two panes stay comparable
    this.cam = new THREE.OrthographicCamera(-1, 1, 1, -1, 0.01, 1000);
    this.scene.add(new THREE.HemisphereLight(0xffffff, 0xd8d2c4, 1.6));
    const d = new THREE.DirectionalLight(0xffffff, 1.4); d.position.set(2, 3, 4); this.cam.add(d); this.scene.add(this.cam);
    this.ctl = new OrbitControls(this.cam, this.r.domElement); this.ctl.enableDamping = true;
    this.obj = null;
    onThemeChange(() => { if (this.obj) this.obj.traverse(o => { if (o.isLineSegments) o.material.color.set(cssVar('--ink') || '#1F2E4D'); }); });
    new ResizeObserver(() => this.resize()).observe(el);
    this.reduce = matchMedia('(prefers-reduced-motion: reduce)').matches;
    const loop = t => {
      if (this.intro && this.obj) {               // fade + settle the new model over 450 ms
        const k = Math.min(1, (t - this.intro) / 450), e = 1 - Math.pow(1 - k, 3);
        this.obj.traverse(o => { if (o.material) o.material.opacity = e * (o.isLineSegments ? .45 : 1); });
        this.obj.scale.setScalar(.92 + .08 * e);
        if (k === 1) { this.obj.traverse(o => { if (o.isMesh) o.material.transparent = false; }); this.intro = 0; }
      }
      this.ctl.update(); this.r.render(this.scene, this.cam); requestAnimationFrame(loop);
    };
    requestAnimationFrame(loop);
    const tools = document.createElement('div'); tools.className = 'tools';
    tools.innerHTML = '<button class="btn" title="Reset view" aria-label="Reset view">Reset</button><button class="btn" title="Show edges only" aria-label="Toggle wireframe">Edges</button>';
    el.append(tools);
    tools.children[0].onclick = () => this.fit();
    tools.children[1].onclick = () => { if (this.mesh) this.mesh.visible = !this.mesh.visible; };
  }
  resize() {
    const w = this.el.clientWidth, h = this.el.clientHeight;
    if (!w || !h) return;
    this.r.setSize(w, h);
    const half = (this.R || 1) * 1.25, a = w / h;          // fit the model's radius, widen with the pane
    this.cam.left = -half * a; this.cam.right = half * a;
    this.cam.top = half; this.cam.bottom = -half;
    this.cam.updateProjectionMatrix();
  }
  clear() { if (this.obj) { this.scene.remove(this.obj); this.obj.traverse(o => { o.geometry?.dispose(); o.material?.dispose(); }); this.obj = this.mesh = null; } }
  load(url, caption) {
    this.el.querySelector('.cap').textContent = caption;
    new STLLoader().load(url, g => {
      this.clear();
      g.computeBoundingSphere(); const c = g.boundingSphere.center; g.translate(-c.x, -c.y, -c.z);
      this.R = g.boundingSphere.radius || 1;
      if (!g.attributes.normal) g.computeVertexNormals();
      this.obj = new THREE.Group();
      this.mesh = new THREE.Mesh(g, new THREE.MeshStandardMaterial({color: 0x9DB0C8, roughness: .6, metalness: .05}));
      this.obj.add(this.mesh);
      if (g.attributes.position.count < 900000)
        this.obj.add(new THREE.LineSegments(new THREE.EdgesGeometry(g, 30), new THREE.LineBasicMaterial({color: cssVar('--ink') || '#1F2E4D', transparent: true, opacity: .45})));
      this.scene.add(this.obj); this.fit();
      if (!this.reduce) { this.obj.traverse(o => { if (o.material) { o.material.transparent = true; o.material.opacity = 0; } }); this.intro = performance.now(); }
    }, undefined, () => { this.el.querySelector('.cap').textContent = `${caption} (could not load)`; });
  }
  fit() {
    const R = this.R || 1;
    this.cam.near = 0.01 * R; this.cam.far = 100 * R;       // the model sits at distance 3R
    this.cam.position.set(R * 1.7, R * 1.3, R * 2.3);
    this.cam.zoom = 1;                                      // OrbitControls zooms an ortho camera by this
    this.ctl.target.set(0, 0, 0);
    this.resize();                                          // rebuilds the frustum from the new radius
    this.ctl.update();
  }
}
const VQ = new Viewer($('vq')), VM = new Viewer($('vm'));

// ---------- status polling
let pt;
async function poll() {
  clearTimeout(pt);
  try {
    ST = await api('/api/status');
    renderJob(ST.job);
    renderSide();
    if (ST.job.state === 'running' && ST.job.kind === 'batch') loadBatch();
    if (lastJob === 'running' && ST.job.state !== 'running') { await loadDbs(); if (ST.job.kind === 'batch') loadBatch(); }
    lastJob = ST.job.state;
    pt = setTimeout(poll, ST.job.state === 'running' ? 1200 : 5000);
  } catch { pt = setTimeout(poll, 4000); }
}
const kick = () => poll();

function renderSide() {
  const a = ST?.active;
  $('sideDb').innerHTML = a ? `Active database
      <div class="name" title="${esc(a.path)}"><i class="dot ${a.levels.length ? 'ready' : ''}" aria-hidden="true"></i><span>${esc(a.name)}</span></div>
      <div class="pills">${a.levels.length ? a.levels.map(l => `<span class="tag good">${LEVEL_NAMES[l]}</span>`).join('') : '<span class="tag">Not built yet</span>'}</div>`
    : 'No database selected';
  $('searchSub').textContent = a ? `Searching ${a.name}${a.levels.length ? '' : ' (build its cache first)'}.` : 'Select a database first, on the Databases page.';
  const sel = $('qLevel'), keep = sel.value;
  sel.innerHTML = (a?.levels || []).map(l => `<option value="${l}">${LEVEL_NAMES[l]}</option>`).join('') || '<option value="">Not built</option>';
  if (a?.levels.includes(keep)) sel.value = keep; else if (a?.levels.length) sel.value = a.levels.at(-1);
  $('go').disabled = !(qFile && a?.levels.length);
  $('bGo').disabled = !(bFiles.length && a?.levels.length);
  renderHome();
}

function renderJob(j) {
  const running = j.state === 'running', mine = running && j.kind === 'build';
  $('build').disabled = running; $('stop').hidden = !mine;
  $('prog').hidden = !mine; $('bProg').hidden = !(running && j.kind === 'batch');
  const w = j.total ? `${100 * j.done / j.total}%` : '0%';
  $('prog').firstChild.style.width = w; $('bProg').firstChild.style.width = w;
  const m = $('buildMsg');
  m.classList.toggle('error', j.state === 'error');
  if (mine) {
    // j.total is the files that still need work; j.files is everything in the folder
    const cached = Math.max(0, (j.files || 0) - j.total);
    m.textContent = j.message || (j.total
      ? `Processing ${j.done} of ${j.total} files at ${LEVEL_NAMES[j.level]}`
        + (cached ? ` · ${cached} already measured` : '')
      : 'Reading the folder…');
  }
  else if (j.kind === 'build' && j.message) m.textContent = j.message;
  if (j.kind === 'batch') $('batchMsg').textContent = running ? `Searching ${j.done} of ${j.total} parts…` : j.message;
}

// ---------- database rows (home + databases page)
const shortPath = p => { const seg = p.split(/[\\/]/).filter(Boolean); return seg.length > 4 ? '…\\' + seg.slice(-3).join('\\') : p; };
function dbRow(d, actions) {
  const on = d.id === DBS.active, lv = d.levels || [];
  return `<div class="db ${on ? 'active' : ''}"><div class="ico" aria-hidden="true">${esc((d.name.replace(/^[^A-Za-z0-9]+/, '')[0] || '?').toUpperCase())}</div>
    <div style="min-width:0"><div class="name"><span>${esc(d.name)}</span>${on ? '<span class="tag good">Selected</span>' : ''}</div>
      <div class="path" title="${esc(d.path)}">${esc(shortPath(d.path))}</div>
      <div class="meta">${d.exists === false ? '<span class="tag bad">Folder not found</span>' : ''}${lv.length ? lv.map(l => `<span class="tag good">${LEVEL_NAMES[l]}</span>`).join('') : '<span class="tag">Not built</span>'}${d.n_indexed ? `<span>${d.n_indexed} models</span>` : ''}</div></div>
    <div class="row">${on ? '' : `<button class="btn" data-sel="${d.id}">Select</button>`}${actions || ''}</div></div>`;
}

// ---------- home
function renderHome() {
  const a = ST?.active, built = a?.levels.length;
  const s = [['Add a folder', 'Point CADFinder at a folder of STL parts.', !!DBS.databases.length, 'database'],
             ['Build its cache', 'Pick a level. Fast is ready in seconds; Maximum compares on all 15 properties.', !!built, 'database'],
             ['Search', 'Drop a part, or a whole folder for batch search.', false, 'search']];
  $('steps').innerHTML = s.map(([t, d, done, p], i) =>
    `<div class="step ${done ? 'done' : ''}"><i>${done ? '✓' : i + 1}</i><h2>${t}</h2><p class="soft small">${d}</p><a class="btn" href="#${p}">${i === 2 ? 'Go to search' : 'Open databases'}</a></div>`).join('');
  const recent = DBS.recent.map(r => DBS.databases.find(d => d.id === r.id)).filter(Boolean);
  $('recent').innerHTML = recent.length ? recent.map(d => dbRow(d)).join('') : '<div class="empty">No databases yet. Add a folder to begin.</div>';
}

// ---------- databases
async function loadDbs() {
  DBS = await api('/api/databases');
  const act = DBS.databases.find(d => d.id === DBS.active);
  $('dbList').innerHTML = DBS.databases.length ? DBS.databases.map(d =>
    dbRow(d, `<button class="btn quiet" data-del="${d.id}" aria-label="Remove ${esc(d.name)}">Remove</button>`)).join('')
    : '<div class="empty">No databases yet. Add a folder above.</div>';
  $('buildCard').hidden = !act;
  if (act) {
    $('buildTitle').textContent = `Build cache for ${act.name}`;
    renderLevels(act);
    renderFails(act);
  }
  renderSide();
}

function renderLevels(db) {
  const prev = document.querySelector('input[name=level]:checked')?.value;
  const pick = prev || (db.levels.at(-1) ?? 'balanced');
  let have = 0;
  $('levels').innerHTML = Object.entries(INFO.levels).map(([lv, L]) => {
    const built = db.levels.includes(lv);
    const html = `<label><input type="radio" name="level" value="${lv}" ${lv === pick ? 'checked' : ''}>
      ${built ? '<span class="built">✓ Built</span>' : ''}<b>${LEVEL_NAMES[lv]}</b>
      <span>${L.descriptors.length} descriptors${have && !built ? `, adds ${L.descriptors.length - have}` : ''}</span></label>`;
    have = L.descriptors.length;
    return html;
  }).join('');
}

function renderFails(db) {
  const f = db.failures || [], el = $('fails');
  el.hidden = !f.length;
  el.querySelector('summary').textContent = `${f.length} file${f.length === 1 ? '' : 's'} could not be read`;
  el.querySelector('ul').innerHTML = f.map(([n, m]) => `<li><b>${esc(n)}</b>: ${esc(m)}</li>`).join('');
}

document.addEventListener('click', async e => {
  const sel = e.target.closest('[data-sel]'), del = e.target.closest('[data-del]');
  try {
    if (sel) { await api(`/api/databases/${sel.dataset.sel}/select`, {json: {}}); await loadDbs(); kick(); toast('Database selected'); }
    if (del) {
      const d = DBS.databases.find(x => x.id === del.dataset.del);
      if (!confirm(`Remove “${d.name}”? Its cache is deleted. The STL folder is not touched.`)) return;
      await api(`/api/databases/${d.id}`, {method: 'DELETE'}); await loadDbs(); kick(); toast('Database removed');
    }
  } catch (err) { toast(err.message); }
});

$('browse').onclick = async () => {
  try { const r = await api('/api/pick_folder', {json: {}}); if (r.path) $('dbPath').value = r.path; } catch (e) { toast(e.message); }
};
$('addDb').onclick = async () => {
  try {
    const r = await api('/api/databases', {json: {path: $('dbPath').value, name: $('dbName').value}});
    await api(`/api/databases/${r.db.id}/select`, {json: {}});
    $('dbPath').value = $('dbName').value = '';
    await loadDbs(); kick(); toast(`Added ${r.db.name}: ${r.n_stl} STL files`);
  } catch (e) { toast(e.message); }
};
$('build').onclick = async () => {
  const level = document.querySelector('input[name=level]:checked')?.value;
  try { await api(`/api/databases/${DBS.active}/build`, {json: {level, rebuild: $('rebuild').checked}}); $('rebuild').checked = false; lastJob = 'running'; kick(); }
  catch (e) { toast(e.message); }
};
$('stop').onclick = async () => { try { await api('/api/job/cancel', {json: {}}); kick(); } catch (e) { toast(e.message); } };

// ---------- drop zones
function dropZone(zone, input, onFiles) {
  zone.onclick = () => input.click();
  zone.onkeydown = e => { if (e.key === 'Enter' || e.key === ' ') { e.preventDefault(); input.click(); } };
  input.onchange = () => onFiles([...input.files]);
  zone.ondragover = e => { e.preventDefault(); zone.classList.add('over'); };
  zone.ondragleave = () => zone.classList.remove('over');
  zone.ondrop = async e => { e.preventDefault(); zone.classList.remove('over'); onFiles(await droppedFiles(e.dataTransfer)); };
}
async function droppedFiles(dt) {     // walks dropped folders too
  const out = [], walk = async en => {
    if (en.isFile) out.push(await new Promise(r => en.file(r)));
    else if (en.isDirectory) { const rd = en.createReader(); let b; do { b = await new Promise(r => rd.readEntries(r)); for (const x of b) await walk(x); } while (b.length); }
  };
  const ents = [...dt.items].map(i => i.webkitGetAsEntry?.()).filter(Boolean);
  if (!ents.length) return [...dt.files];
  for (const en of ents) await walk(en);
  return out;
}
const isStl = f => f.name.toLowerCase().endsWith('.stl');

// ---------- search
dropZone($('qDrop'), $('qFile'), fs => {
  const f = fs.find(isStl);
  if (!f) return toast('Choose an .stl file');
  qFile = f; $('qDrop').firstChild.textContent = `${f.name} (${fmtSize(f.size)}) `;
  VQ.load(URL.createObjectURL(f), f.name); renderSide();
});
$('go').onclick = async () => {
  const fd = new FormData(); fd.append('file', qFile); fd.append('top_k', $('qK').value); fd.append('level', $('qLevel').value);
  $('go').disabled = true; $('searchMsg').textContent = 'Reading the part and comparing…';
  try { show(await api('/api/search', {method: 'POST', body: fd})); }
  catch (e) { $('searchMsg').textContent = e.message; }
  finally { $('go').disabled = false; }
};

function show(res) {
  CUR = res;
  $('searchMsg').textContent = `${res.hits.length} matches from ${res.stats.models_compared} models · ${LEVEL_NAMES[res.level] || ''} level · ${Math.round(res.stats.total_ms)} ms`;
  $('results').hidden = false;
  $('hits').innerHTML = res.hits.map((h, i) => `<li><button role="option" data-hit="${i}" aria-selected="false">
      <span class="rk">${h.rank}</span><span class="nm" title="${esc(h.path)}">${esc(h.name)}${h.exact_match ? ' <span class="tag good">Same file</span>' : ''}</span><span class="sc">${pct(h.score)}</span></button></li>`).join('');
  $('hits').classList.remove('arrive'); void $('hits').offsetWidth; $('hits').classList.add('arrive');
  if (res.hits.length) pickHit(0);
}
$('hits').onclick = e => { const b = e.target.closest('[data-hit]'); if (b) pickHit(+b.dataset.hit); };
$('hits').onkeydown = e => {
  const cur = [...$('hits').querySelectorAll('[data-hit]')].findIndex(b => b.getAttribute('aria-selected') === 'true');
  if (e.key === 'ArrowDown' || e.key === 'ArrowUp') { e.preventDefault(); pickHit(Math.max(0, Math.min(CUR.hits.length - 1, cur + (e.key === 'ArrowDown' ? 1 : -1)))); }
};

function pickHit(i) {
  const h = CUR.hits[i];
  $('hits').querySelectorAll('[data-hit]').forEach((b, k) => b.setAttribute('aria-selected', k === i));
  $('hits').querySelector(`[data-hit="${i}"]`).focus({preventScroll: true});
  VM.load(`/api/stl?path=${encodeURIComponent(h.path)}`, h.name);
  $('why').innerHTML = whyHtml(h, CUR.descriptors);
  $('why').classList.remove('fresh'); void $('why').offsetWidth; $('why').classList.add('fresh');
}

function whyHtml(h, names) {
  const pd = h.per_descriptor, r = h.reasons || {similar: [], different: []};
  const col = z => z >= .5 ? 'var(--good)' : z <= -.5 ? 'var(--bad)' : 'var(--neutral)';
  return `<div class="row" style="align-items:baseline"><div class="grow"><h2 style="margin:0">${esc(h.name)}</h2>
      <div class="small soft">${esc(h.label)}${h.size ? ` · ${fmtSize(h.size)}` : ''}</div></div>
      <div class="score">${pct(h.score)}</div><span class="soft small">similar</span></div>
    <div class="row noprint" style="margin:10px 0 16px"><a class="btn" href="/api/stl?download=1&path=${encodeURIComponent(h.path)}">Save STL</a></div>
    <h3>Why it matches</h3><ul class="reasons sim">${r.similar.map(s => `<li>${esc(s)}</li>`).join('')}</ul>
    ${r.different.length ? `<h3>Where it differs</h3><ul class="reasons dif">${r.different.map(s => `<li>${esc(s)}</li>`).join('')}</ul>` : ''}
    <h3>All descriptors</h3>
    <div class="bars">${names.map(n => `<button class="dlink" data-desc="${n}" title="What ${esc(label(n))} means">${esc(label(n))}</button>
      <div class="bar" role="img" aria-label="${esc(label(n))} similarity ${pd[n].similarity.toFixed(2)}"><i style="width:${Math.max(0, Math.min(1, pd[n].similarity)) * 100}%;background:${col(pd[n].z)}"></i></div>
      <span class="v">${pd[n].similarity.toFixed(2)}</span><span class="r">#${pd[n].rank}</span>`).join('')}</div>
    <div class="legend"><span><i style="background:var(--good)"></i>Unusually close for this database</span><span><i style="background:var(--bad)"></i>Unusually far</span><span>#rank among all models on that descriptor</span></div>`;
}

// ---------- batch
dropZone($('bDrop'), $('bFiles'), fs => {
  bFiles = fs.filter(isStl);
  $('bDrop').firstChild.textContent = bFiles.length ? `${bFiles.length} STL files selected ` : 'No .stl files in that selection. Drop STL files or a folder here ';
  renderSide();
});
$('bGo').onclick = async () => {
  const fd = new FormData(); bFiles.forEach(f => fd.append('files', f, f.webkitRelativePath || f.name));
  fd.append('top_k', $('bK').value);
  try { await api('/api/batch', {method: 'POST', body: fd}); lastJob = 'running'; kick(); loadBatch(); }
  catch (e) { toast(e.message); }
};
$('bRetry').onclick = async () => { try { await api(`/api/batch/${BATCH.id}/retry`, {json: {}}); kick(); } catch (e) { toast(e.message); } };
$('bPrint').onclick = () => print();
$('bCsv').onclick = () => {
  const q = s => `"${String(s ?? '').replace(/"/g, '""')}"`;
  const lines = [['part', 'status', 'rank', 'match', 'similarity', 'top descriptors', 'matches on', 'differs in'].join(',')];
  for (const r of BATCH.rows) {
    if (!r.hits.length) lines.push([q(r.name), r.status, '', '', '', '', '', q(r.error)].join(','));
    for (const h of r.hits) lines.push([q(r.name), r.status, h.rank, q(h.name), h.score.toFixed(4), q(h.top_descriptors.map(label).join(', ')),
      q(h.reasons.similar.join(' | ')), q(h.reasons.different.join(' | '))].join(','));
  }
  const a = document.createElement('a');
  a.href = URL.createObjectURL(new Blob([lines.join('\n')], {type: 'text/csv'}));
  a.download = `cadfinder_batch_${BATCH.id}.csv`; a.click();
};
let openRow = null;
async function loadBatch() {
  BATCH = await api('/api/batch').catch(() => null);
  $('bOut').hidden = !BATCH;
  if (!BATCH) return;
  const ok = BATCH.rows.filter(r => r.status === 'success').length, bad = BATCH.rows.filter(r => r.status === 'failed').length;
  $('bTitle').textContent = `${BATCH.rows.length} parts · ${ok} searched${bad ? ` · ${bad} failed` : ''} · ${BATCH.db.name}`;
  $('bRetry').hidden = !bad;
  $('bRows').innerHTML = BATCH.rows.map((r, i) => {
    const h = r.hits[0];
    const main = `<tr class="click" data-row="${i}"><td>${esc(r.name)}</td><td class="status-${r.status}">${r.status === 'success' ? 'Done' : r.status === 'failed' ? 'Failed' : 'Waiting'}</td>
      <td>${h ? esc(h.name) : r.error ? `<span class="small soft">${esc(r.error)}</span>` : ''}</td><td class="mono">${h ? pct(h.score) : ''}</td>
      <td class="small">${h ? whyShort(h) : ''}</td></tr>`;
    const det = openRow === i && r.hits.length ? `<tr class="detail"><td colspan="5"><table>${r.hits.map(x => `<tr><td class="mono">${x.rank}</td><td>${esc(x.name)}</td><td class="mono">${pct(x.score)}</td>
      <td class="small"><b>${whyShort(x)}</b><br>${x.reasons.similar.map(esc).join('<br>')}${x.reasons.different.length ? `<br><span style="color:var(--bad)">${x.reasons.different.map(esc).join('<br>')}</span>` : ''}</td></tr>`).join('')}</table></td></tr>` : '';
    return main + det;
  }).join('');
}
$('bRows').onclick = e => { const tr = e.target.closest('[data-row]'); if (tr) { openRow = openRow === +tr.dataset.row ? null : +tr.dataset.row; loadBatch(); } };

// ---------- history
async function loadHistory() {
  const H = await api('/api/history');
  $('hRows').innerHTML = H.length ? H.map(h => `<tr class="click" data-h="${h.id}"><td>${esc(h.query_name)}</td><td>${esc(h.db.name)}</td>
    <td>${LEVEL_NAMES[h.level] || ''}</td><td>${esc(h.top || '')}</td><td class="mono">${h.score != null ? pct(h.score) : ''}</td>
    <td class="small soft">${new Date(h.t * 1000).toLocaleString()}</td><td><button class="btn quiet" data-hdel="${h.id}">Delete</button></td></tr>`).join('')
    : '<tr><td colspan="7" class="empty">No searches yet.</td></tr>';
}
$('hRows').onclick = async e => {
  const d = e.target.closest('[data-hdel]');
  if (d) { e.stopPropagation(); await api(`/api/history/${d.dataset.hdel}`, {method: 'DELETE'}); return loadHistory(); }
  const tr = e.target.closest('[data-h]');
  if (!tr) return;
  const res = await api(`/api/history/${tr.dataset.h}`);
  location.hash = 'search';
  VQ.load(`/api/query_stl/${res.id}`, res.query_name);
  show(res);
};
$('hClear').onclick = async () => { if (confirm('Clear all search history?')) { await api('/api/history', {method: 'DELETE'}); loadHistory(); } };

// ---------- descriptor cards
function renderDeck() {
  if (!INFO || $('deck').children.length) return;
  $('deck').innerHTML = Object.entries(INFO.descriptors).map(([n, d]) => `
    <button class="pc" data-card="${n}" aria-pressed="false" aria-label="${esc(d.label)}: turn the card over">
      <div class="inner">
        <div class="face"><h3>${esc(d.label)}</h3><div class="sub">${d.dim} numbers per part</div>
          <div class="pair">
            <figure><img src="parts/${n}_a.png" alt="${esc(d.a)}" loading="lazy"><figcaption>${esc(d.a)}</figcaption></figure>
            <figure><img src="parts/${n}_b.png" alt="${esc(d.b)}" loading="lazy"><figcaption>${esc(d.b)}</figcaption></figure>
          </div>
          <div class="meaning">Tells these two apart. Looks at ${esc(d.meaning)}.</div>
          <div class="lv">${d.levels.map(l => `<span class="tag">${LEVEL_NAMES[l]}</span>`).join('')}</div>
          <div class="flip">Click to see how</div></div>
        <div class="face back"><h3>${esc(d.label)}</h3>
          <dl><dt class="s">${esc(d.a)} against ${esc(d.b)}</dt><dd>${esc(d.apart)}</dd>
            <dt class="d">Why it exists</dt><dd>${esc(d.why)}</dd>
            <dt class="b">Blind spot</dt><dd>${esc(d.blind)}</dd></dl>
          <div class="flip">Click to turn back</div></div>
      </div></button>`).join('');
}
$('deck').onclick = e => {
  const c = e.target.closest('[data-card]');
  if (c) c.setAttribute('aria-pressed', c.getAttribute('aria-pressed') !== 'true');
};
function openCard(name) {
  location.hash = 'guide'; go('guide');
  const c = $('deck').querySelector(`[data-card="${name}"]`);
  if (!c) return;
  $('deck').querySelectorAll('[data-card]').forEach(x => x.setAttribute('aria-pressed', 'false'));
  c.setAttribute('aria-pressed', 'true');
  c.scrollIntoView({block: 'center', behavior: matchMedia('(prefers-reduced-motion: reduce)').matches ? 'auto' : 'smooth'});
  c.focus({preventScroll: true});
}
document.addEventListener('click', e => { const d = e.target.closest('[data-desc]'); if (d) openCard(d.dataset.desc); });

// ---------- first-run guide (skippable; replay from the sidebar)
const TOUR = [
  ['home', '#brand', 'Welcome to CADFinder', 'CADFinder finds CAD parts that look alike in a folder of STL files, and tells you why. This short guide shows the main steps. You can skip it at any time.'],
  ['database', '#dbPath', 'Add a database', 'A database is any folder of STL files. Type its path or click Browse. Your files are never changed.'],
  ['database', '#levels', 'Pick a level and build', 'Fast compares 5 shape properties and is ready in seconds. Maximum uses all 15. Each level reuses the work of the one before it, and you can stop a build and continue later.'],
  ['search', '#qDrop', 'Search with a part', 'Drop an STL file here. You get the closest parts, side-by-side 3D views, and the reasons: which descriptors match and which differ.'],
  ['batch', '#bDrop', 'Search many parts at once', 'Drop a folder of parts. Each one gets its own matches and reasons. Export the results as CSV or PDF.'],
  ['history', '[data-nav=history]', 'Every search is kept', 'Open any of your last 50 searches again, in full.'],
  ['guide', '#deck', 'What the 15 descriptors mean', 'Each card shows one thing CADFinder measures, what it tells apart, and what it cannot see. Turn a card over for the detail. Descriptor names in a result link straight here.'],
  ['contact', '[data-nav=contact]', 'Need help?', 'Contact & support has the phone number, email and website. You can replay this guide from the sidebar.'],
];
let tourEls = null;
function tourEnd() {
  tourEls?.forEach(e => e.remove()); tourEls = null;
  document.removeEventListener('keydown', tourKey);
  api('/api/tour_done', {json: {}}).catch(() => {});
}
function tourKey(e) { if (e.key === 'Escape') tourEnd(); }
function tourShow(i) {
  const [page, sel, title, text] = TOUR[i];
  location.hash = page; go(page);
  if (page === 'guide') renderDeck();
  let el = document.querySelector(sel);
  if (!el || !el.offsetParent) el = document.querySelector(`[data-nav=${page}]`);
  el.scrollIntoView({block: 'center'});
  const r = el.getBoundingClientRect(), pad = 6;
  if (!tourEls) {
    tourEls = ['tour-dim', 'tour-spot', 'tour-card'].map(c => { const d = document.createElement('div'); d.className = c; document.body.append(d); return d; });
    tourEls[2].setAttribute('role', 'dialog'); tourEls[2].setAttribute('aria-modal', 'true'); tourEls[2].setAttribute('aria-labelledby', 'tourTitle');
    document.addEventListener('keydown', tourKey);
  }
  const [, spot, card] = tourEls;
  Object.assign(spot.style, {left: `${r.left - pad}px`, top: `${r.top - pad}px`, width: `${r.width + 2 * pad}px`, height: `${r.height + 2 * pad}px`});
  const last = i === TOUR.length - 1;
  card.innerHTML = `<div class="count">Step ${i + 1} of ${TOUR.length}</div><h2 id="tourTitle" style="margin:4px 0 6px">${title}</h2><p class="soft">${text}</p>
    <div class="row"><button class="btn quiet" data-t="skip">Skip guide</button><span class="grow"></span>
    ${i ? '<button class="btn" data-t="back">Back</button>' : ''}<button class="btn primary" data-t="next">${last ? 'Finish' : 'Next'}</button></div>`;
  const right = r.right + 380 < innerWidth;
  Object.assign(card.style, right ? {left: `${r.right + 20}px`, top: `${Math.max(16, Math.min(r.top, innerHeight - card.offsetHeight - 16))}px`}
                                  : {left: `${Math.max(16, Math.min(r.left, innerWidth - 376))}px`, top: `${Math.min(r.bottom + 16, innerHeight - card.offsetHeight - 16)}px`});
  card.onclick = e => { const t = e.target.dataset.t; if (t === 'skip' || (t === 'next' && last)) tourEnd(); else if (t) tourShow(i + (t === 'next' ? 1 : -1)); };
  card.querySelector('[data-t=next]').focus();
}
$('tourAgain').onclick = e => { e.preventDefault(); tourShow(0); };

// ---------- start
(async () => {
  INFO = await api('/api/info');
  await loadDbs();
  go(location.hash.slice(1));
  await poll();
  if (!ST?.tour_done) tourShow(0);
})();
