// CADFinder screens: libraries, adding, building, results in 3D and as a drawing, and every message card.
// Batch, History and Help are in extras.js. Everything that comes from a file, a folder or the server
// goes through esc() before it is put in the page.
import {buildSeconds, roughTime, levelBars, groupHits, rowLabel, sizeNote, sizeFormat, newest} from './geometry.js';
import {drawSmall, Pane, linkPanes} from './viewer.js';
import {drawSheet} from './drawing.js';
import {openBatch, openHistory, openHelp, measureCard} from './extras.js';

// ---------- small helpers
const $ = id => document.getElementById(id);
const esc = s => String(s ?? '').replace(/[&<>"']/g, c => ({'&': '&amp;', '<': '&lt;', '>': '&gt;', '"': '&quot;', "'": '&#39;'}[c]));
const num = n => Number(n || 0).toLocaleString('en-US');
const count = (n, one, many = one + 's') => `${num(n)} ${n === 1 ? one : many}`;
const list = a => new Intl.ListFormat('en-GB').format(a);
const score = s => (Math.abs(s) < .0005 ? 0 : s).toFixed(3);
const isStl = name => /\.stl$/i.test(name);
const wait = ms => new Promise(r => setTimeout(r, ms));
const settle = p => p.then(value => ({value}), error => ({error}));
const enc = encodeURIComponent;
const stlUrl = path => `/api/stl?path=${enc(path)}`;
const theme = () => document.documentElement.dataset.theme === 'dark' ? 'dark' : 'paper';
const text = (id, t) => { if ($(id).textContent !== t) $(id).textContent = t; };

async function api(url, o = {}) {              // errors carry the server's `code` and the HTTP status
  if (o.json !== undefined) o = {method: 'POST', body: JSON.stringify(o.json), headers: {'Content-Type': 'application/json'}};
  const r = await fetch(url, o), j = await r.json().catch(() => ({}));
  if (!r.ok) throw Object.assign(new Error(j?.error || r.statusText || 'The app did not answer'), {...j, status: r.status});
  return j;
}

// Replace a block only when it really changed, and give the keyboard focus back to the same control.
const shown = new WeakMap();
function put(el, html) {
  if (shown.get(el) === html) return;
  const f = el.contains(document.activeElement) && document.activeElement.dataset;
  shown.set(el, html);
  el.innerHTML = html;
  if (f) (f.key && el.querySelector(`[data-key="${CSS.escape(f.key)}"]`)
    || f.act && el.querySelector(`[data-act="${CSS.escape(f.act)}"]${f.arg === undefined ? '' : `[data-arg="${CSS.escape(f.arg)}"]`}`))?.focus({preventScroll: true});
  paint(el);
}

let toastTimer;
function toast(t) { text('toast', t); $('toast').classList.add('on'); clearTimeout(toastTimer); toastTimer = setTimeout(() => $('toast').classList.remove('on'), 3600); }

const btn = ([label, act, arg], i = 0) => `<button type="button" class="btn ${i ? '' : 'main'}" data-act="${act}" ${arg === undefined ? '' : `data-arg="${esc(arg)}"`}>${esc(label)}</button>`;
/** The one message card. actions: [[label, act, arg], ...], the first one is the main button. */
const notice = (title, body, actions = [], picture = '') => `<div class="notice" role="group" aria-label="${esc(title)}">${picture}<div><h3>${esc(title)}</h3><p>${esc(body)}</p>
  ${actions.length ? `<div class="row">${actions.map(btn).join('')}</div>` : ''}</div></div>`;

// ---------- small drawings, with a plain outline until they are ready. size = px on screen, or thin lines turn faint
const PICS = new Map(), DIAG = new Map();
const picKey = (url, size) => `${theme()}|${size}|${url}`;
const OUTLINE = '<svg viewBox="0 0 100 100" aria-hidden="true"><path d="M50 22 78 36 78 66 50 80 22 66 22 36Z M22 36 50 50 78 36 M50 50 50 80" vector-effect="non-scaling-stroke"/></svg>';
function pic(url, size) {
  const have = url && PICS.get(picKey(url, size));
  return `<span class="pic" ${url ? `data-draw="${esc(url)}" data-size="${size}"` : ''}>${have ? `<img src="${have}" alt="">` : OUTLINE}</span>`;
}
function paint(root) {                         // also called for the whole page when the theme changes
  for (const el of root.querySelectorAll('[data-draw]')) {
    const url = el.dataset.draw, size = +el.dataset.size, key = picKey(url, size);
    if (PICS.has(key)) { el.innerHTML = `<img src="${PICS.get(key)}" alt="">`; continue; }
    drawSmall(url, size).then(r => {
      if (!r) return;
      PICS.set(key, r.image); DIAG.set(url, r.diagonal);
      if (key === picKey(url, size) && el.isConnected) el.innerHTML = `<img src="${r.image}" alt="">`;
      rowNotes();
    });
  }
}

// ---------- words
const LEVEL = {fast: 'Fast', balanced: 'Balanced', high: 'High', maximum: 'Maximum'};
const ADDS = {fast: 'Edges, flat faces, diameters, overall size', balanced: 'Adds holes, proportions, which way faces point',
              high: 'Adds cutouts, wall thickness, bulk', maximum: 'Adds facing walls, pattern around the axis'};
const TEST_PARTS = '1,771';        // size of the same-part test behind the server's hit_rate values
// measure: [name, how a match differs in it]
const MEASURE = {dad: ['Edges', 'Edges differ'], paf: ['Flat faces', 'Flat faces differ'], crs_r: ['Diameters', 'Diameters differ'],
  d1: ['Reach from the centre', 'Proportions differ'], phd: ['Holes', 'Holes differ'], d2: ['Overall proportions', 'Proportions differ'],
  triangle: ['Slenderness', 'Proportions differ'], shps: ['Which way faces point', 'Face directions differ'], lbe: ['Cutouts', 'Cutouts differ'],
  mts: ['Wall for its size', 'Wall differs'], d4: ['Bulk', 'Bulk differs'], ncf: ['Facing walls', 'Facing walls differ'],
  crs_a: ['Pattern around the axis', 'Pattern differs']};
const measure = n => INFO.descriptors[n]?.label || n;
const ordinal = n => `${n}${n % 100 > 10 && n % 100 < 14 ? 'th' : {1: 'st', 2: 'nd', 3: 'rd'}[n % 10] || 'th'}`;

// ---------- state
let INFO = null, ST = null, DBS = {databases: [], active: null, recent: []}, ORDER = [];
let PAGE = '', ARG = '';
const CHECK = {}, HUSH = {};                   // folder checks per library; the changes put away with "Search anyway"
const changes = id => `${CHECK[id]?.new}|${CHECK[id]?.gone}`;
const job = () => ST?.job || {state: 'idle'};
const running = () => job().state === 'running';
const findDb = id => DBS.databases.find(d => d.id === id);
const active = () => findDb(DBS.active);
const building = db => running() && job().kind === 'build' && job().db === db.id;
const queued = db => !building(db) && (job().queue || []).includes(db.id);
/** Levels that can be searched right now. While a library builds, only what this build has finished. */
const levelsOf = db => ORDER.filter(l => (building(db) ? job().ready || [] : db.levels || []).includes(l));
const top = db => levelsOf(db).at(-1);

// ---------- moving between screens
const PAGES = ['search', 'batch', 'libraries', 'add', 'building', 'history', 'help'];      // left to right, as in the bar
let leave = null, BATCH = null;                // stops the extras screen on show; files dropped for a batch
const CTX = {api, notice, go, library: () => active(), level: () => { const db = active(); return db && top(db); }, openSearch};
function go(to) { if (location.hash === '#' + to) route(); else location.hash = to; }
function route(first = false) {
  let [page, arg = ''] = location.hash.slice(1).split('/').map(decodeURIComponent);
  if (!PAGES.includes(page)) [page, arg] = ['libraries', ''];
  const from = PAGE, oldTab = document.querySelector('.tabs [aria-current]')?.getBoundingClientRect();
  PAGE = page; ARG = arg;
  const extra = ['batch', 'history', 'help'].includes(page);
  leave?.(); leave = null;
  document.querySelectorAll('.page').forEach(s => s.classList.toggle('on', s.id === (extra ? 'p-extra' : 'p-' + page)));
  const tab = {add: 'libraries', building: 'libraries', batch: 'search'}[page] || page;
  document.querySelectorAll('[data-nav]').forEach(a => a.dataset.nav === tab ? a.setAttribute('aria-current', 'page') : a.removeAttribute('aria-current'));
  if (page === 'libraries') { renderLibs(); loadDbs().then(checkLibs, e => console.warn(e.message)); }
  if (page === 'add') openAdd();
  if (page === 'building') { renderBuild(); readFailures(); }
  if (page === 'search') renderSearch();
  if (page === 'batch') { leave = openBatch($('p-extra'), BATCH || [], CTX); BATCH = null; }
  if (page === 'history') leave = openHistory($('p-extra'), CTX);
  if (page === 'help') leave = openHelp($('p-extra'), CTX, arg || undefined);
  renderBar();
  if (from && from !== page) arrive(from, oldTab);
  if (first !== true && !(page === 'search' && RES)) document.querySelector('.page.on h1')?.focus({preventScroll: true});
}
window.addEventListener('hashchange', route);
/** The new screen slides in from the side its tab is on, its cards follow one by one, and the orange line moves to its tab. */
function arrive(from, oldTab) {
  if (matchMedia('(prefers-reduced-motion: reduce)').matches) return;
  const page = document.querySelector('.page.on'), tab = document.querySelector('.tabs [aria-current]');
  const easing = 'cubic-bezier(.2,.8,.2,1)', side = Math.sign(PAGES.indexOf(PAGE) - PAGES.indexOf(from));
  page.animate([{opacity: 0, transform: `translateX(${side * 56}px)`}, {}], {duration: 380, easing});
  page.querySelectorAll('.lib, .add, .lv, .drop, .x-pc, .x-card').forEach((el, i) =>
    el.animate([{opacity: 0, transform: 'translateY(22px)'}, {}], {duration: 420, delay: Math.min(i, 8) * 45, easing, fill: 'backwards'}));
  if (!tab) return;
  const to = tab.getBoundingClientRect();
  tab.animate([{transform: oldTab ? `translateX(${oldTab.left - to.left}px) scaleX(${oldTab.width / to.width})` : 'scaleX(0)', transformOrigin: oldTab ? '0 0' : '50% 0'},
               {transform: 'none', transformOrigin: oldTab ? '0 0' : '50% 0'}], {duration: 380, easing, pseudoElement: '::after'});
}

function renderBar() {
  const db = PAGE === 'search' && RES ? findDb(RES.db.id) || RES.db : active();
  $('libBox').hidden = !db || !['search', 'batch'].includes(PAGE);
  if (!db) return;
  $('libBox').firstElementChild.textContent = db.name;
  $('libBox').lastElementChild.textContent = db.n_indexed ? count(db.n_indexed, 'part') : '';
  $('libBox').title = `${db.name}: choose another library`;
}
function setTheme(t) {
  if (t === 'dark') document.documentElement.dataset.theme = 'dark'; else delete document.documentElement.dataset.theme;
  document.querySelectorAll('[data-act=theme]').forEach(b => b.setAttribute('aria-pressed', b.dataset.arg === t));
}

// ---------- status: a quiet loop that only touches what changed
let pollTimer, was = '';
async function poll() {
  clearTimeout(pollTimer);
  try {
    ST = await api('/api/status');
    const j = job(), now = [j.state, j.kind, j.db, j.ready, j.queue].join('|');
    if (now !== was) {
      was = now; STOPPING = false;
      await loadDbs();
      if (PAGE === 'building') readFailures();
      if (PAGE === 'libraries') checkLibs();
    }
    if (PAGE === 'libraries' && DBS.databases.some(d => d.exists === false)) {      // its drive may be back
      const away = () => DBS.databases.filter(d => d.exists === false).length, n = away();
      await loadDbs();
      if (away() !== n) checkLibs();
    }
    if (PAGE === 'libraries') libProgress();
    if (PAGE === 'building') renderBuild();
    if (PAGE === 'search') renderStart();
  } catch (e) { console.warn('status:', e.message); }        // the server is busy: ask again
  clearTimeout(pollTimer);
  pollTimer = setTimeout(poll, running() ? 1200 : 5000);
}
async function loadDbs() {
  DBS = await api('/api/databases');
  for (const d of DBS.databases) if (d.exists && CHECK[d.id]?.state === 'missing') delete CHECK[d.id];
  if (PAGE === 'libraries') renderLibs();
  if (PAGE === 'add') renderAdd();
  renderBar();
}
async function select(id) {
  if (id !== DBS.active) WANT = null;
  dropSearch();
  await api(`/api/databases/${enc(id)}/select`, {json: {}});
  await loadDbs();
}
async function startBuild(id, level) {
  await api(`/api/databases/${enc(id)}/build`, {json: {level, queue: true}});
  delete CHECK[id]; delete FAILS[id]; delete HUSH[id];
  await poll();                                // first, so the building screen opens on the new job
  go('building/' + id);
}

// ---------- 1 libraries
const wanted = db => db.levels?.at(-1) || top(db) || 'fast';     // the level an update or a rebuild should reach
const moved = db => notice('This folder has moved', `${db.path} is not there any more. If it is on another drive, reconnect it.`,
                           [['Find the folder', 'relink', db.id], ['Remove', 'remove', db.id]]);
const older = db => notice('One quick rebuild needed', 'This library was built by an older version. It takes a few seconds and nothing is measured again.', [['Rebuild', 'update', db.id]]);
/** Why a build ended early. again: the action that takes it up once more. */
const brokeOff = (db, {code, message}, again) => code === 'folder_gone'
  ? notice('The folder disappeared during the build', `${db.path} cannot be reached. Everything measured so far is kept. Reconnect the drive and carry on, or find the folder.`, [['Carry on', ...again], ['Find the folder', 'relink', db.id]])
  : code === 'disk_full' ? notice('The disk is full', 'Up to 200 parts since the last save will be measured again. Free some space, then carry on.', [['Carry on', ...again]])
  : notice('The build did not finish', message || 'Everything saved so far is kept.', [['Carry on', ...again]]);
function libProblem(db) {
  const c = CHECK[db.id];
  if (db.exists === false || c?.state === 'missing') return moved(db);
  if (building(db) || queued(db)) return '';
  if (db.last_error) return brokeOff(db, db.last_error, ['update', db.id]);
  if (c?.state === 'stale') return older(db);
  if (c?.state !== 'outdated' || HUSH[db.id] === changes(db.id)) return '';
  const add = c.new || 0, gone = c.gone || 0;
  const title = add && gone ? `${count(add, 'new file')} and ${num(gone)} gone since the last build` : gone ? `${count(gone, 'file')} gone since the last build`
    : add ? `${count(add, 'new file')} since the last build` : 'This folder has changed since the last build';
  return notice(title, gone && !add ? 'They still show up in searches until you update.' : 'They will not show up in searches until you update.',
                [['Update', 'update', db.id], ['Search anyway', 'searchAnyway', db.id]]);
}
function libState(db) {
  const lv = levelsOf(db), to = (page, label) => `<button type="button" class="link" data-act="go" data-arg="${page}/${esc(db.id)}" ${label ? '' : 'data-progress'}>${label}</button>`;
  return building(db) || queued(db) ? to('building', '') : !lv.length ? to('add', 'Not built yet. Choose a level')
    : lv.length === ORDER.length ? `<span class="soft">Built to ${LEVEL[lv.at(-1)]}</span>` : to('add', `Built to ${LEVEL[lv.at(-1)]}. Add a more exact level`);
}
function libCard(db) {
  const have = levelsOf(db), n = CHECK[db.id]?.n_files ?? db.n_files, failed = CHECK[db.id]?.failed?.length;
  return `<article class="lib" data-lib="${esc(db.id)}">
    ${pic(db.cover && db.exists !== false ? stlUrl(db.cover) : '', 330)}
    <div class="name"><h2 class="grow"><button type="button" class="open cut" data-act="openLib" data-arg="${esc(db.id)}" title="${esc(db.name)}: ${esc(db.path)}">${esc(db.name)}</button></h2>
      ${n ? `<span class="head">${count(n, 'file')}</span>` : ''}</div>
    <div class="state">${libState(db)}</div>
    <div class="steps small">${ORDER.map(l => `<span class="${have.includes(l) ? 'has' : ''}"><i></i>${LEVEL[l]}<span class="sr">${have.includes(l) ? ' ready' : ' not built'}</span></span>`).join('')}</div>
    ${libProblem(db)}
    <div class="foot small">${failed ? `<button type="button" class="link quiet" data-act="go" data-arg="building/${esc(db.id)}">${count(failed, 'part')} not measured</button>` : '<span></span>'}
      ${db.exists === false ? '' : `<button type="button" class="link quiet" data-act="remove" data-arg="${esc(db.id)}" aria-label="Remove ${esc(db.name)}">Remove</button>`}</div></article>`;
}
function renderLibs() {
  text('libSub', DBS.databases.length ? 'Open one, or drop a part straight onto it.' : 'Add a folder of STL files to begin.');
  put($('libs'), DBS.databases.map(libCard).join('') + `<div class="add"><h2>Add a library</h2>
    <p class="soft">Any folder of STL files. Your files are only read, never changed or uploaded.</p>
    <button type="button" class="btn main" data-act="newLib">Choose a folder</button></div>`);
  libProgress();
}
function libProgress() {
  for (const el of $('libs').querySelectorAll('[data-progress]')) {
    const db = findDb(el.closest('[data-lib]').dataset.lib), j = job();
    const t = !db ? '' : building(db) ? `Building ${LEVEL[j.pass || j.level]}${j.total ? `, ${Math.floor(100 * j.done / j.total)}%` : ''}` : 'Waiting to build';
    if (el.textContent !== t) el.textContent = t;
  }
}
let checking = false;
async function checkLibs() {                   // one at a time: each check reads a whole folder
  if (checking) return;
  checking = true;
  for (const db of [...DBS.databases]) {
    if (PAGE !== 'libraries') break;
    if (db.exists === false || building(db)) continue;
    const r = await settle(api(`/api/databases/${enc(db.id)}/check`, {json: {level: db.levels?.at(-1)}}));
    if (r.value && findDb(db.id)) { CHECK[db.id] = r.value; if (PAGE === 'libraries') renderLibs(); }
  }
  checking = false;
}
/** A question in the dialog. answers: [[value, label], ...]. Escape answers ''. */
async function ask(title, body, answers) {
  $('dlg').innerHTML = `<form method="dialog"><h2 id="dlgHead">${esc(title)}</h2>${body}
    <div class="row">${answers.map(([v, l], i) => `<button class="btn ${i ? '' : 'main'}" value="${v}">${l}</button>`).join('')}</div></form>`;
  $('dlg').returnValue = '';
  $('dlg').showModal();
  await new Promise(done => $('dlg').addEventListener('close', done, {once: true}));
  return $('dlg').returnValue;
}
/** The Windows folder dialog; in a plain browser there is none, so ask for the path. */
async function askFolder(title) {
  const r = await settle(api('/api/pick_folder', {json: {}}));
  if (r.value) return r.value.path;
  const say = await ask(title, `<label class="soft" style="display:block;margin-top:14px">Path of the folder
    <input type="text" spellcheck="false" autocomplete="off"></label>`, [['ok', 'Use this folder'], ['', 'Cancel']]);
  return say === 'ok' ? $('dlg').querySelector('input').value.trim() : '';
}

// ---------- 2 add a library, or a level
let COUNT = null, PICK = 'balanced', byHand = false, countTimer, PATH0 = '';     // PATH0: a folder already picked on the libraries screen
const counting = newest();
function openAdd() {
  COUNT = null; byHand = false; PICK = 'balanced';
  $('path').value = findDb(ARG)?.path || PATH0;
  PATH0 = '';
  renderAdd();
  countFolder();
}
async function countFolder() {
  const path = $('path').value.trim();
  const {stale, value: r} = await counting(path ? settle(api('/api/databases/count', {json: {path}})) : Promise.resolve({}));
  if (stale) return;
  COUNT = r.error ? {error: r.error.message} : r.value || null;
  const db = findDb(COUNT?.known);
  if (db && !byHand) PICK = ORDER.find(l => !db.levels.includes(l)) || ORDER.at(-1);
  renderAdd();
}
function renderAdd() {
  if (!INFO) return;                           // typed before the app had started: route() draws it
  const c = COUNT, db = findDb(c?.known), here = findDb(ARG), n = c?.n_stl || 0, ok = n > 0, built = db?.levels || [];
  text('addTitle', here ? `Add a level to ${here.name}` : 'Add a library');
  $('count').className = c?.error ? 'bad' : 'good';
  put($('count'), c?.error ? esc(c.error) : !ok ? '' : `${count(n, 'STL file')} found, including the folders inside it.${db && !here
    ? ` <span class="soft">This folder is already the library ${esc(db.name)}.</span> <button type="button" class="link" data-act="openLib" data-arg="${esc(db.id)}">Open it</button>` : ''}`);
  put($('addNote'), c && !c.error && !n ? notice('No STL files in this folder', 'CADFinder reads STL files only. Nothing was added.', [['Choose another folder', 'pick']]) : '');
  const L = INFO.levels, most = L[ORDER.at(-1)].descriptors.length, have = built.length ? L[built.at(-1)].ms_per_part : 0;
  const time = l => !ok ? '' : built.includes(l) ? 'Built'
    : roughTime(have ? buildSeconds(n, L[l].ms_per_part - have + INFO.pass_ms, INFO.pass_ms, INFO.workers, true)     // only the added measures
                     : buildSeconds(n, L[l].ms_per_part, INFO.pass_ms, INFO.workers, l === 'fast'));
  text('timeHead', built.length ? 'Time to add' : 'First build');
  put($('lvRows'), ORDER.map(l => `<label class="lv"><input type="radio" name="level" value="${l}" data-key="lv-${l}" ${l === PICK ? 'checked' : ''}>
    <span class="head">${LEVEL[l]}</span>
    <span class="dots" role="img" aria-label="${L[l].descriptors.length} of ${most} measures">${Array.from({length: most}, (_, i) => `<i class="${i < L[l].descriptors.length ? 'has' : ''}"></i>`).join('')}</span>
    <span>${ADDS[l]}</span><span class="head">${L[l].hit_rate ? Math.round(L[l].hit_rate * 100) + '%' : '–'}</span><span>${time(l)}</span></label>`).join(''));
  text('lvFoot', `"Right part first" is how often the correct part came top in a test of ${TEST_PARTS} parts.${ok ? ` Times are estimates for ${n === 1 ? 'this 1 file' : `these ${num(n)} files`}.` : ''}`);
  $('buildBtn').disabled = !ok;
  text('buildBtn', `${built.includes(PICK) ? 'Update' : 'Build'} ${LEVEL[PICK]}`);
}
$('path').addEventListener('input', () => { clearTimeout(countTimer); COUNT = null; renderAdd(); countTimer = setTimeout(countFolder, 450); });
$('lvRows').addEventListener('change', e => { PICK = e.target.value; byHand = true; renderAdd(); });

// ---------- 3 building
let STOPPING = false, RATE = {key: ''};
const FAILS = {};                              // per library: {level, failed: [[file, reason]], below: [levels without a failure]}
async function readFailures() {
  const db = findDb(ARG);
  if (!db || building(db) || db.exists === false) return;
  const per = [];
  for (const l of db.levels) {
    const r = await settle(api(`/api/databases/${enc(db.id)}/check`, {json: {level: l}}));
    if (r.value?.failed) per.push([l, r.value.failed]);
  }
  const most = Math.max(0, ...per.map(p => p[1].length)), worst = per.find(p => p[1].length === most);
  FAILS[db.id] = most ? {level: worst[0], failed: worst[1], below: per.filter(p => !p[1].length).map(p => p[0])} : null;
  if (PAGE === 'building') renderBuild();
}
function failCard(db) {
  const f = FAILS[db.id];
  if (!f) return '';
  const n = f.failed.length, them = n === 1 ? 'it' : 'them';
  // the reason names the measure by the server's label (.tech), or says there is no shape
  const names = new Set(f.failed.map(([, why]) => Object.keys(INFO.descriptors).find(d => why.includes(INFO.descriptors[d].tech)) || why));
  const one = names.size === 1 ? [...names][0] : '';
  const why = INFO.descriptors[one] ? `The ${one === 'mts' ? 'wall thickness' : measure(one).toLowerCase()} measure failed on ${them}.`
    : one || 'The list gives the reason for each.';
  return notice(`${count(n, 'part')} could not be measured at ${LEVEL[f.level]}`,
    `${why}${f.below.length ? ` ${list(f.below.map(l => LEVEL[l]))} still ${f.below.length > 1 ? 'find' : 'finds'} ${them}.` : ''}`,
    [[n === 1 ? 'See the part' : `See the ${num(n)} parts`, 'failed', db.id]], pic(stlUrl(`${db.path}\\${f.failed[0][0]}`), 90));
}
function timeLeft(j) {                         // from the speed seen so far in the last long pass
  const key = `${j.db}|${j.pass}`, t = Date.now() / 1000;
  if (RATE.key !== key || j.done < RATE.done) RATE = {key, t, done: j.done};
  const did = j.done - RATE.done, took = t - RATE.t;
  return j.pass === j.level && did >= 3 && took > 2 && j.done < j.total ? roughTime((j.total - j.done) * took / did) : '';
}
function renderBuild() {
  const db = findDb(ARG);
  if (!db) return go('libraries');
  const j = job(), live = building(db), waits = queued(db), mine = j.kind === 'build' && j.db === db.id, now = LEVEL[j.pass || j.level];
  const ready = ORDER.filter(l => (mine ? j.ready || [] : db.levels).includes(l)), finished = mine && !live && j.state === 'idle' && ready.includes(j.level);
  const failed = !live && !waits && (mine ? j.state === 'error' : !!db.last_error), stopped = mine && !live && !finished && !failed;
  const rows = mine && !finished ? levelBars(j, ORDER).map(r => !live && db.levels.includes(r.level) ? {...r, fraction: 1, state: 'ready'} : r) : ORDER.filter(l => db.levels.includes(l)).map(level => ({level, fraction: 1, state: 'ready'}));
  const rest = rows.filter(r => r.state !== 'ready').map(r => LEVEL[r.level]), can = ready.map(l => LEVEL[l]), left = live ? timeLeft(j) : '';

  text('bNow', 'Library');
  text('bName', db.name); $('bName').title = db.path;
  put($('bPic'), pic(db.cover && db.exists !== false ? stlUrl(db.cover) : '', 440));
  text('bHead', live && can.length ? 'You can search already' : live ? `Building ${now}` : waits ? `${db.name} is waiting`
    : db.levels.length && !failed && !stopped ? `${db.name} is ready` : db.name);
  text('bSub', live && can.length ? `${list(can)} ${can.length > 1 ? 'are' : 'is'} ready.${rest.length ? ` ${list(rest)} ${rest.length > 1 ? 'carry' : 'carries'} on in the background${left ? `, about ${left} left` : ''}.` : ''}`
    : live ? `You can search as soon as ${now} is done${left ? `, in about ${left}` : ''}.`
    : !waits && !failed && !stopped && db.n_indexed ? `${num(db.n_indexed)} of ${count(db.n_files, 'part')} can be searched.` : '');
  const other = findDb(j.db)?.name, inBatch = j.kind === 'batch';
  put($('bNote1'), waits ? notice(inBatch ? 'A batch search is still running' : `${other || 'Another library'} is still building`, `${db.name} starts as soon as it is done.`,
      running() ? [[inBatch ? 'Stop the batch search' : `Stop ${other || 'it'}`, 'stop']] : [])
    : failed ? brokeOff(db, mine ? j : db.last_error, mine ? ['carryOn', j.level] : ['update', db.id])
    : stopped ? notice(j.total ? `Stopped at ${num(j.done)} of ${num(j.total)}` : 'Stopped', j.rebuild ? 'Only what this rebuild measured is kept.' : 'Everything measured so far is kept.', [['Carry on', 'carryOn', j.level]]) : '');
  $('bNote1').style.marginBottom = $('bNote1').innerHTML ? '28px' : '0';

  put($('bLevels'), rows.map(r => `<div data-level="${r.level}"><div class="lvrow"><span class="head">${LEVEL[r.level]}</span><b class="cnt" style="font-weight:600"></b></div>
    <div class="track" role="progressbar" aria-label="${LEVEL[r.level]}" aria-valuemin="0" aria-valuemax="100"><i></i></div></div>`).join(''));
  rows.forEach((r, i) => {                     // patched in place, so the bars glide and nothing is redrawn
    const el = $('bLevels').children[i], c = el.querySelector('.cnt'), pct = Math.round(100 * r.fraction);
    el.className = r.state;
    c.className = 'cnt ' + (r.state === 'ready' ? 'good' : r.state === 'waiting' ? 'soft' : '');
    const t = r.state === 'ready' ? 'Ready' : r.state === 'waiting' ? (live ? 'Waiting' : '') : j.total ? `${num(j.done)} of ${count(j.total, 'part')}` : live ? 'Reading the folder' : '';
    if (c.textContent !== t) c.textContent = t;
    el.querySelector('i').style.width = `${pct}%`;
    el.querySelector('.track').setAttribute('aria-valuenow', pct);
  });
  const best = live ? ready.at(-1) : db.levels.at(-1);
  $('bGo').hidden = !best; $('bGo').dataset.arg = db.id; text('bGo', best ? `Search with ${LEVEL[best]}` : '');
  $('bStop').hidden = !live; $('bStop').disabled = STOPPING;
  text('bHint', !live ? '' : STOPPING ? 'Stopping after the parts in progress.' : j.rebuild ? 'Stopping keeps only what this rebuild has measured since it began.' : 'Stopping keeps everything measured so far. Building again carries on from there.');
  put($('bNote2'), live || waits ? '' : failCard(db));
}

// ---------- 4 search, before there is a result
let RES = null, HELD = null, QFILE = null, QURL = '', WANT = null, NOTE = null, BUSY = false;   // HELD: a reply that waits behind a card
const searching = newest();
const dropSearch = () => { searching(Promise.resolve()); BUSY = false; };      // whatever is still being searched no longer counts
function renderSearch() {
  $('start').hidden = !!RES; $('work').hidden = !RES;
  renderStart();
}
/** NOTE is {html, form}: the message above the drop zone, and whether the drop zone stays. */
function renderStart() {
  if (RES || PAGE !== 'search') return;
  const db = active(), have = db ? levelsOf(db) : [], want = WANT || have.at(-1);
  text('sHead', db ? `Search ${db.name}` : 'Search'); $('sHead').title = db?.path || '';
  text('sSub', BUSY ? `Measuring ${QFILE.name} and comparing it.` : have.length ? 'The closest parts come first, with what is alike and what is different.' : '');
  let note = NOTE;
  if (!db) note = {html: DBS.databases.length ? notice('No library chosen', 'Choose the library to search first.', [['Choose a library', 'go', 'libraries']])
    : notice('No library yet', 'Add a folder of STL files, then search it with any part.', [['Add a library', 'newLib']]), form: false};
  else if (!have.length && !note) note = {html: noLevel(db), form: false};
  put($('sNote'), BUSY ? '' : note?.html || '');
  $('sForm').hidden = BUSY || note?.form === false;
  put($('sLevel'), ORDER.map(l => `<option value="${l}">${LEVEL[l]}${have.includes(l) ? '' : ' (not built)'}</option>`).join(''));
  if ($('sLevel').value !== want) $('sLevel').value = want || ORDER[0];
  text('sDropHead', QFILE ? QFILE.name : 'Drop a part here');
  $('sAgain').hidden = !QFILE; $('sFile').classList.toggle('main', !QFILE); text('sFile', QFILE ? 'Choose another file' : 'Choose a file');
}
const noLevel = db => building(db) || queued(db)
  ? notice(`${db.name} is still building`, 'You can search as soon as Fast is ready.', [['See the progress', 'go', 'building/' + db.id]])
  : db.exists === false ? moved(db)
  : notice(`${db.name} is not built yet`, 'Building measures every part once. After that a search takes seconds.', [['Choose a level', 'go', 'add/' + db.id]]);
const levelCard = (db, asked, used, act) => {
  const pct = l => Math.round((INFO.levels[l]?.hit_rate || 0) * 100);
  return {form: false, html: notice(`${LEVEL[asked]} is not built for ${db.name}`,
    `Searching at ${LEVEL[used]} instead.${pct(used) && pct(asked) ? ` The right part comes first ${pct(used)}% of the time, not ${pct(asked)}%.` : ''}`,
    [[`Search at ${LEVEL[used]}`, act, used], [`Build ${LEVEL[asked]}`, 'buildLevel', `${db.id}/${asked}`]])};
};
function searchProblem(e, db, file) {          // one card per error code in the contract
  const card = (title, body) => ({html: notice(title, body, [['Choose a file', 'file']]), form: true});
  switch (e.code) {
    case 'not_stl': return card(`${file.name} is not an STL file`, 'Save it as STL from your CAD program, then drop it here.');
    case 'no_shape': return card('There is no shape in this file', 'It holds no surfaces to measure. Try exporting it again.');
    case 'broken_file': return card('This file cannot be read', `${file.name} is empty or damaged. Try exporting it again.`);
    case 'not_measured': return card('This part could not be measured', 'One of the measures failed on it. Try exporting it again.');
    case 'stale': return {html: older(db), form: false};
    case 'building': case 'not_built': return {html: noLevel(db), form: false};
    case 'no_library': return null;            // renderStart() shows its own card when nothing is chosen
    default: return {html: notice('The search did not finish', e.message, [['Search again', 'again']]), form: true};
  }
}
async function searchFile(file, level) {
  const db = active();
  dropSearch();
  QFILE = file; RES = HELD = NOTE = null;
  if (PAGE !== 'search') { history.pushState(null, '', '#search'); route(true); }
  renderBar();
  const have = db ? levelsOf(db) : [], asked = level || WANT || have.at(-1);
  if (!isStl(file.name)) { NOTE = searchProblem({code: 'not_stl'}, db, file); QFILE = null; return renderSearch(); }
  if (!have.length) return renderSearch();     // no library, not built, or still building: renderStart() says which
  if (!have.includes(asked)) { NOTE = levelCard(db, asked, have.at(-1), 'searchAt'); renderSearch(); return $('sNote').querySelector('button').focus(); }
  BUSY = true; renderSearch();
  const body = new FormData();
  body.append('file', file); body.append('level', asked);
  body.append('top_k', Math.min(100, Math.max(1, Math.round(+$('sTop').value) || 10)));
  const {stale, value: r} = await searching(settle(api('/api/search', {method: 'POST', body})));
  if (stale) return;
  BUSY = false;
  if (r.error) { NOTE = searchProblem(r.error, db, file); return renderSearch(); }
  show(r.value);
}
/** Shows a reply, or first the card that has to come before it. */
function show(res) {
  res.asked ??= res.level; res.close ??= true;                     // searches saved before this work lack these
  res.hits.forEach(h => { h.same ??= !!h.exact_match; });
  QURL = `/api/query_stl/${enc(res.id)}`; HELD = res;
  if (res.asked !== res.level) NOTE = levelCard(res.db, res.asked, res.level, 'showHeld');
  else if (!res.close || !res.hits.length) NOTE = nothingClose(res);
  else return openResult(res);
  RES = null; renderSearch(); if (PAGE === 'search') $('sNote').querySelector('button')?.focus();
}
/** A saved search from History. */
function openSearch(rec) {
  dropSearch(); QFILE = RES = null;
  history.pushState(null, '', '#search'); route(true);
  show(rec);
}
function nothingClose(res) {
  const seen = DBS.recent.map(r => r.id), rank = d => (seen.indexOf(d.id) + 1) || 99;
  const other = DBS.databases.filter(d => d.id !== res.db.id && d.exists !== false && levelsOf(d).length).sort((a, b) => rank(a) - rank(b))[0];
  return {form: false, html: notice(`Nothing close in ${res.db.name}`,
    res.hits.length ? `The best of ${count(res.stats.models_compared, 'part')} scores only ${score(res.hits[0].score)}, so this part looks new.` : 'There was nothing to compare it with.',
    [...(other ? [[`Search ${other.name} too`, 'searchOther', other.id]] : []), ...(res.hits.length ? [['Show it anyway', 'showHeld']] : [['Choose a file', 'file']])], pic(QURL, 90))};
}
async function queryFile() {                   // the part on screen, also when it came from History
  if (QFILE) return QFILE;
  const res = RES || HELD, r = await fetch(`/api/query_stl/${enc(res.id)}`);
  if (!r.ok) throw new Error('The file of this search is no longer kept');
  return new File([await r.blob()], res.query_name);
}

// ---------- 4 results
let SEL = -1, PAIR = null, MODE = '3d', VIEW = 'all', ALL = false, paneA, paneB, sheetFor = '';
const PAIRS = new Map();
const picked = newest();
function openResult(res) {
  RES = res; NOTE = HELD = null; SEL = -1; ALL = false; MODE = '3d'; VIEW = 'all'; PAIRS.clear();
  renderSearch(); renderBar();
  shown.delete($('capA')); put($('capA'), caption('Your part', res.query_name, 'bad'));
  if (!paneA) { paneA = new Pane($('paneA'), {mine: true}); paneB = new Pane($('paneB'), {mine: false}); }
  linkPanes(paneA, paneB, false); paneA.clear(); paneA.setView('all'); paneB.setView('all');
  paneA.load(QURL).then(r => { if (RES === res) setFine('capA', r); });
  renderList();
  pick(order()[0], true);
  const at = document.activeElement;           // the arrow keys should work at once, but never take focus from a control in use
  if (PAGE === 'search' && (at === document.body || !at.offsetParent)) $('list').querySelector('[aria-selected=true]').focus();
}
const caption = (head, name, cls = '') => `<b class="head ${cls}">${esc(head)}</b><span class="small soft cut" title="${esc(name)}">${esc(name)}</span><span class="small soft dims"></span><span class="small soft fine"></span>`;
const rankText = h => h.rank === 1 ? 'Closest' : `${ordinal(h.rank)} closest`;
const setFine = (id, r) => { $(id).querySelector('.fine').textContent = r?.ok && !r.detailed ? 'Too detailed to outline' : ''; };
const box = m => { const v = [m.length, m.width, m.height], small = Math.max(...v) < 10, {show} = sizeFormat(m); return v.map(x => small ? show(x) : Math.round(x)).join(' × '); };
/** Hit indexes in the order they are listed: the same part first, then the similar ones. */
const order = () => { const g = groupHits(RES.hits); return [...g.same, ...g.similar].map(h => RES.hits.indexOf(h)); };
function renderList() {
  const g = groupHits(RES.hits);
  const row = h => {
    const i = RES.hits.indexOf(h), l = rowLabel(h, RES.hits);
    return `<button type="button" class="hit" role="option" aria-selected="false" tabindex="-1" data-act="hit" data-arg="${i}" title="${esc(h.path)}">
      ${pic(stlUrl(h.path), 52)}<span class="tx"><span class="nm cut">${esc(l.name)}</span>${l.folder ? `<span class="small soft cut">in ${esc(l.folder)}</span>` : ''}<span class="small soft cut note"></span></span><span class="head">${score(h.score)}</span></button>`;
  };
  const group = (title, id, hits) => hits.length ? `<div role="group" aria-labelledby="${id}"><h3 id="${id}">${title}</h3>${hits.map(row).join('')}</div>` : '';
  shown.delete($('list'));
  put($('list'), `<div class="mine">${pic(QURL, 64)}<div class="grow"><div class="cut" style="font-weight:600" title="${esc(RES.query_name)}">${esc(RES.query_name)}</div>
      <div class="small soft" id="mineBox">Your part</div><button type="button" class="link small" data-act="file">Search with another part</button></div></div>
    <div role="listbox" aria-label="Matches">${group('Already in your library', 'gSame', g.same)}${group('Similar', 'gLike', g.similar)}</div>
    <p class="small soft">${count(RES.stats.models_compared, 'part')} searched${LEVEL[RES.level] ? ` at ${LEVEL[RES.level]}` : ''}<br><button type="button" class="link small" data-act="changeLevel">Change level</button></p>`);
  rowNotes();
}
const ranked = h => Object.entries(h.per_descriptor || {}).filter(([n]) => INFO.descriptors[n]).map(([n, d]) => ({n, s: d.similarity})).sort((a, b) => b.s - a.s);
/** Second line of a row: the size against yours, or what differs when the size is the same. */
function rowNotes() {
  if (!RES) return;
  const mine = DIAG.get(QURL);
  for (const el of $('list').querySelectorAll('.hit')) {
    const h = RES.hits[+el.dataset.arg], d = DIAG.get(stlUrl(h.path)), n = el.querySelector('.note');
    const size = mine && d ? sizeNote(d / mine) : '', far = ranked(h).at(-1);
    const t = h.exact_match ? 'The same file' : size === 'Same size' && far?.s < .95 ? `${MEASURE[far.n]?.[1] || measure(far.n) + ' differs'}${h.same ? ' a little' : ''}` : size;
    if (n.textContent !== t) n.textContent = t;
  }
}

async function pick(i, first = false) {
  if (i === SEL) return;
  const res = RES, h = res.hits[i];
  SEL = i; PAIR = null; sheetFor = '';
  $('list').querySelectorAll('.hit').forEach(b => {
    const on = +b.dataset.arg === i;
    b.setAttribute('aria-selected', on); b.tabIndex = on ? 0 : -1;
    if (on && !first) { b.focus({preventScroll: true}); b.scrollIntoView({block: 'nearest'}); }
  });
  linkPanes(paneA, paneB, false); paneB.clear(); $('sheet').replaceChildren();       // never an old picture under a new name
  shown.delete($('capB')); put($('capB'), caption(rankText(h), h.name));
  text('stageMsg', 'Lining up the two parts…');
  renderWhy(); renderStage();
  if (!PAIRS.has(h.path)) {                    // holding an arrow key must not ask the server for every row it passes
    if ((await picked(wait(first ? 0 : 140))).stale || RES !== res) return;
    PAIRS.set(h.path, settle(api(`/api/pair?qid=${enc(res.id)}&path=${enc(h.path)}`)));
  }
  let {stale, value: r} = await picked(PAIRS.get(h.path));
  if (stale || RES !== res) return;
  if (r.error) {
    PAIRS.delete(h.path);
    const gone = r.error.status === 404 && (await settle(fetch(stlUrl(h.path), {method: 'HEAD'}))).value?.status === 404;
    if (RES !== res || SEL !== i) return;
    r = {value: {failed: true, gone, aligned: false}};
  }
  PAIR = r.value;
  if (PAIR.yours) {
    $('mineBox').textContent = `Your part, ${box(PAIR.yours)}`;
    $('capA').querySelector('.dims').textContent = box(PAIR.yours);
    $('capB').querySelector('.dims').textContent = box(PAIR.match);
  }
  text('stageMsg', '');
  renderWhy(); renderStage();
  if (PAIR.gone) return;
  const {stale: late, value: drawn} = await picked(paneB.load(stlUrl(h.path), PAIR.aligned ? PAIR.turn : null));
  if (late || RES !== res) return;
  setFine('capB', drawn);
  if (!drawn.ok) { if (MODE === '3d') text('stageMsg', 'This part could not be drawn.'); return; }
  linkPanes(paneA, paneB, !!PAIR.aligned);
}
function renderStage() {
  const sheet = MODE === 'drawing';
  document.querySelectorAll('.tab').forEach(b => b.setAttribute('aria-pressed', b.dataset.arg === MODE));
  document.querySelectorAll('[data-act=view]').forEach(b => b.setAttribute('aria-pressed', b.dataset.arg === VIEW));
  $('views').hidden = sheet; $('sheetNote').hidden = !sheet || !PAIR?.yours; $('sheet').hidden = !sheet;
  $('halves').classList.toggle('flat', sheet);
  if (!sheet || !PAIR || PAIR.gone) return;
  if (!PAIR.yours) return text('stageMsg', 'The sizes of this pair could not be worked out, so there is no drawing.');
  const h = RES.hits[SEL], id = `${RES.id}|${h.path}`;
  if (sheetFor === id) return;
  sheetFor = id;
  settle(drawSheet($('sheet'), QURL, stlUrl(h.path), PAIR, {your: ['Your part', RES.query_name], match: [rankText(h), h.name]})).then(({value: r, error}) => {
    if (sheetFor !== id) return;
    if (error) console.warn(error);
    if (r?.ok || r?.stale) return;
    sheetFor = '';
    if (MODE === 'drawing') text('stageMsg', 'This pair could not be drawn.');
  });
}

const sameSize = () => sizeNote(PAIR?.ratio) === 'Same size';
function headline(h) {
  const s = sizeNote(PAIR?.ratio).replace('×', ' times').replace(/^S/, 's');
  return `${h.same ? 'Same shape' : 'Similar shape'}${s ? `, ${s}` : ''}`;
}
const wall = ({yours: y, match: m}) => {
  const f = sizeFormat(y, m);
  return y.wall != null && m.wall != null && f.same(y.wall - m.wall) ? `a ${f.show(y.wall)} mm wall` : '';
};
const bar = ({n, s}, far) => `<button type="button" class="meas ${far ? 'far' : ''}" data-act="card" data-arg="${esc(n)}" title="What this measure looks at"><span class="nm">${esc(measure(n))}</span>
  <span class="bit"><i style="width:${Math.max(0, Math.min(1, s)) * 100}%"></i></span><span class="head">${(Math.abs(s) < .005 ? 0 : s).toFixed(2)}</span></button>`;

function renderWhy() {
  const h = RES.hits[SEL], p = PAIR, all = ranked(h), acts = [], larger = p?.yours && h.same && !sameSize();
  let out = `<h2>${headline(h)}</h2>`;
  if (p?.gone) out += notice('The matching file is gone', `${h.name} was moved or deleted after the build. The score still stands, but it cannot be drawn.`, [['Update the library', 'update', RES.db.id]]);
  else if (p?.yours && !p.aligned) out += notice('These two face different ways', 'CADFinder could not match their directions, so each is drawn the way its file is saved.',
                                                 MODE === '3d' ? [['Turn it myself', 'turn']] : []);
  if (MODE === 'drawing' && p?.yours) out += sizesTable(p);
  else {
    if (larger) out = notice(headline(h), 'Size does not count towards the score. Check it before you reuse the part.', [['Compare sizes', 'mode', 'drawing']]) + out.replace(/^<h2>.*?<\/h2>/, '');
    else if (p?.yours) {
      const w = wall(p), same = sameSize(), {yours: y, match: m} = p, mm = sizeFormat(y, m).show;
      out += `<div class="sizebox"><b>${w ? `Both have ${w}` : y.wall != null && m.wall != null ? `Wall ${mm(y.wall)} mm, on the match ${mm(m.wall)} mm` : 'Overall size'}</b>
        <span class="small soft">Overall size ${same ? 'is the same' : 'differs'}. Size is not part of the score.</span></div>`;
      acts.push(['Compare sizes', 'mode', 'drawing']);
    }
    if (ALL) out += `<h3>All ${all.length} measures</h3>${all.map(m => bar(m, m.s < .9)).join('')}<p style="margin-top:12px"><button type="button" class="link" data-act="all">Show fewer</button></p>`;
    else {
      const alike = all.slice(0, Math.min(3, Math.ceil(all.length / 2))).filter(m => m.s >= .5);
      const far = all.slice(alike.length).slice(-3).filter(m => m.s < .995).reverse();
      out += `${alike.length ? `<h3>What is alike</h3>${alike.map(m => bar(m)).join('')}` : ''}${far.length ? `<h3>What is different</h3>${far.map(m => bar(m, true)).join('')}` : ''}`;
      if (all.length > alike.length + far.length) out += `<p style="margin-top:12px"><button type="button" class="link" data-act="all">Show all ${all.length} measures</button></p>`;
    }
  }
  if (!p?.gone) acts.push(['Show in folder', 'reveal', h.path]);
  put($('why'), out + (acts.length ? `<div class="acts">${acts.map(btn).join('')}</div>` : ''));
}

// ---------- 5 sizes, beside the drawing
function sizesTable(p) {
  const {yours: y, match: m} = p, same = '<span class="good">Same</span>', f = sizeFormat(y, m), mm = f.show;
  const plus = d => f.same(d) ? same : `${d > 0 ? '+' : '−'}${mm(Math.abs(d))}`;
  const times = r => Math.abs(r - 1) < .005 ? same : `${r.toFixed(r > .95 && r < 1.05 || r < .1 ? 2 : 1)}×`;
  const amount = v => v >= 1000 ? num(Math.round(v)) : v > 0 && v < .005 ? '&lt; 0.01' : '';
  const big = v => amount(v) || v.toFixed(v < 1 ? 2 : v < 10 ? 1 : 0), vol = v => amount(v) || v.toFixed(v < 1 ? 2 : 1);
  // a value the server could not work out shows a dash, and so does its difference
  const row = (name, k, per, show, diff) => { const a = y[k], b = m[k], none = a == null || b == null;
    return `<tr><th scope="row">${name}</th>${[a, b].map(v => `<td class="head">${v == null ? '–' : show(v / per)}</td>`).join('')}<td class="head">${none ? '–' : diff(a, b)}</td></tr>`; };
  const less = (a, b) => plus(b - a), ratio = (a, b) => a ? times(b / a) : '–';
  const d = ['length', 'width', 'height'].map(k => m[k] - y[k]), w = wall(p);
  return `<p class="soft">${w ? `Both are made from ${w}. ` : ''}${d.every(f.same) ? 'Every overall size is the same.' : d.every(x => x > 0 && !f.same(x)) ? 'Every overall size is larger on the match.'
    : d.every(x => x < 0 && !f.same(x)) ? 'Every overall size is smaller on the match.' : 'Some overall sizes differ on the match.'}</p>
    <table class="sizes"><thead><tr><th><span class="sr">Size</span></th><th>Yours</th><th>Match</th><th>Difference</th></tr></thead><tbody>
    ${row('Length', 'length', 1, mm, less)}${row('Width', 'width', 1, mm, less)}${row('Height', 'height', 1, mm, less)}${row('Wall', 'wall', 1, mm, less)}
    ${row('Surface, cm²', 'area', 100, big, ratio)}${row('Volume, cm³', 'volume', 1000, vol, ratio)}
    </tbody></table><p class="small soft">STL files do not store units. These are read as millimetres.</p>`;
}

$('list').addEventListener('keydown', e => {
  const step = {ArrowDown: 1, ArrowUp: -1, Home: -1e9, End: 1e9}[e.key];
  if (!step || !e.target.closest('.hit')) return;
  e.preventDefault();
  const o = order();
  pick(o[Math.max(0, Math.min(o.length - 1, o.indexOf(SEL) + step))]);
});

// ---------- everything a button can do
const takeBatch = files => { BATCH = files; go('batch'); };
const ACTS = {
  go, theme: t => { setTheme(t); paint(document); return api('/api/theme', {json: {theme: t}}); },
  openLib: async id => { await select(id); RES = NOTE = HELD = QFILE = null; go('search'); },
  searchAnyway: id => { HUSH[id] = changes(id); return ACTS.openLib(id); },
  update: id => startBuild(id, wanted(findDb(id))),
  buildLevel: arg => startBuild(...arg.split('/')),
  carryOn: level => startBuild(ARG, level),
  remove: async id => {
    const d = findDb(id);
    if (!confirm(`Remove “${d.name}”? Its measurements are deleted. The folder of STL files is not touched.`)) return;
    await api(`/api/databases/${enc(id)}`, {method: 'DELETE'});
    delete CHECK[id]; if (RES?.db.id === id) RES = null;
    await loadDbs(); if (PAGE === 'search') renderSearch(); toast(`${d.name} was removed`);
  },
  relink: async id => {
    const path = await askFolder('Where is this folder now?');
    if (!path) return;
    const url = `/api/databases/${enc(id)}/relink`, {error: e} = await settle(api(url, {json: {path}}));
    if (e && e.code !== 'few_match') throw e;
    if (e) {
      const say = await ask(`Only ${num(e.found)} of ${count(e.total, 'part')} ${e.found === 1 ? 'is' : 'are'} in this folder`, '<p>The measurements of the others will be removed.</p>',
                            [['use', 'Use this folder'], ['other', 'Choose another folder']]);
      if (say === 'other') return ACTS.relink(id);
      if (say !== 'use') return;
      await api(url, {json: {path, confirm: true}});
    }
    delete CHECK[id]; delete HUSH[id]; await poll(); await loadDbs();
    go((findDb(id).levels.length || queued(findDb(id)) ? 'building/' : 'add/') + id);
  },
  newLib: async () => {
    const r = await settle(api('/api/pick_folder', {json: {}}));
    if (r.value && !r.value.path) return;      // the dialog was closed
    PATH0 = r.value?.path || ''; go('add');
    if (r.error) setTimeout(() => $('path').focus(), 50);          // no dialog here: the path can be typed
  },
  pick: async () => {
    const r = await settle(api('/api/pick_folder', {json: {}}));
    if (r.error) { toast(r.error.message); return $('path').focus(); }
    if (r.value.path) { $('path').value = r.value.path; byHand = false; await countFolder(); }
  },
  buildPicked: async () => {
    $('buildBtn').disabled = true;
    try {
      const id = COUNT.known || (await api('/api/databases', {json: {path: COUNT.path}})).db.id;
      await select(id); await startBuild(id, PICK);
    } finally { renderAdd(); }
  },
  stop: async () => {
    if (job().rebuild && !confirm('Stop the rebuild? Only what it has measured since it began is kept. The rest has to be measured again.')) return;
    STOPPING = true; if (PAGE === 'building') renderBuild(); await settle(api('/api/job/cancel', {json: {}})); await poll(); },
  failed: id => {
    const f = FAILS[id];
    $('dlg').innerHTML = `<form method="dialog"><h2 id="dlgHead">Not measured at ${LEVEL[f.level]}</h2><ul>${f.failed.map(([n, why]) => `<li><b style="font-weight:600">${esc(n)}</b><br><span class="soft">${esc(why)}</span></li>`).join('')}</ul><button class="btn main">Close</button></form>`;
    $('dlg').showModal();
  },
  file: () => { $('file').value = ''; $('file').click(); },
  again: () => searchFile(QFILE),
  changeLevel: async () => { QFILE = await queryFile(); if (RES.db.id !== DBS.active && findDb(RES.db.id)) await select(RES.db.id); RES = NOTE = null; renderSearch(); renderBar(); $('sLevel').focus(); },
  searchAt: level => searchFile(QFILE, level),
  showHeld: () => {
    const res = HELD;
    if (res.asked !== res.level) { res.asked = res.level; return show(res); }        // the level is agreed; it may still be far off
    openResult(res);
  },
  searchOther: async id => { const f = await queryFile(); await select(id); await searchFile(f); },
  hit: i => pick(+i),
  mode: m => { MODE = m; text('stageMsg', PAIR ? '' : 'Lining up the two parts…'); renderWhy(); renderStage(); if (!document.activeElement.classList.contains('tab')) document.querySelector(`.tab[data-arg="${m}"]`).focus(); },
  view: v => { VIEW = v; paneA.setView(v); paneB.setView(v); renderStage(); },
  turn: () => { $('paneB').querySelector('canvas').focus(); toast('Drag either part, or use the arrow keys, to turn it on its own'); },
  all: () => { ALL = !ALL; renderWhy(); $('why').querySelector('[data-act=all]').focus({preventScroll: true}); },
  reveal: path => api('/api/reveal', {json: {path}}),
  card: n => measureCard(n, CTX),
};
document.addEventListener('click', async e => {
  const el = e.target.closest('[data-act]');
  if (!el || el.closest('#p-extra') && !el.closest('.notice')) return;               // extras.js answers for its own buttons
  try { await ACTS[el.dataset.act]?.(el.dataset.arg); } catch (err) { console.warn(err.message); toast(err.message); }
});
$('sLevel').addEventListener('change', e => { WANT = e.target.value; });
$('file').addEventListener('change', e => { const f = [...e.target.files]; if (f.length > 1) takeBatch(f); else if (f[0]) searchFile(f[0]); });

// ---------- dropping files, anywhere in the window
async function dropped(dt) {                   // walks dropped folders too
  const out = [], walk = async en => {
    if (en.isFile) out.push(await new Promise((r, no) => en.file(r, no)));
    else if (en.isDirectory) { const rd = en.createReader(); let b; do { b = await new Promise((r, no) => rd.readEntries(r, no)); for (const x of b) await walk(x); } while (b.length); }
  };
  const ents = [...dt.items].map(i => i.webkitGetAsEntry?.()).filter(Boolean);
  if (!ents.length) return {files: [...dt.files], folder: false};
  const folder = ents.some(x => x.isDirectory);
  for (const en of ents) await walk(en);
  return {files: out, folder};
}
let over = null;
function mark(el) { if (over !== el) { over?.classList.remove('over'); el?.classList.add('over'); over = el; } }
const holdsFiles = e => [...(e.dataTransfer?.types || [])].includes('Files');
document.addEventListener('dragover', e => { if (holdsFiles(e)) { e.preventDefault(); mark(e.target.closest?.('.lib') || (PAGE === 'search' ? $('sDrop') : null)); } });
document.addEventListener('dragleave', e => { if (!e.relatedTarget) mark(null); });
document.addEventListener('drop', async e => {
  if (!holdsFiles(e)) return;
  e.preventDefault(); mark(null);
  const lib = e.target.closest?.('.lib')?.dataset.lib;
  try {
    const {files, folder} = await dropped(e.dataTransfer);
    if (lib) await select(lib);
    if (folder || files.length > 1 || PAGE === 'batch') takeBatch(files);
    else if (files.length) await searchFile(files[0]);
  } catch (err) { console.warn(err.message); toast(err.message); }
});

// ---------- start
setTheme(theme());
(async () => {
  try {
    INFO = await api('/api/info'); ORDER = Object.keys(INFO.levels); INFO.pass_ms ??= 300;
    for (const [n, d] of Object.entries(INFO.descriptors)) { d.tech = d.label; d.label = MEASURE[n]?.[0] || d.label; }    // one plain name everywhere
    CTX.info = INFO;
    ST = await api('/api/status'); await loadDbs();
  } catch (e) { return toast(`CADFinder did not start: ${e.message}`); }
  route(true); poll();
})();
