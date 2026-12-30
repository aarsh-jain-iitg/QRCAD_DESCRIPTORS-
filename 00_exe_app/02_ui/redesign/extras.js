// CADFinder redesign: batch search, history, help (measure cards and contact).
// Exports openBatch, openHistory, openHelp, measureCard. ctx: {api, notice, go, library, level, info, openSearch}.

const esc = s => String(s ?? '').replace(/[&<>"']/g, c => ({'&': '&amp;', '<': '&lt;', '>': '&gt;', '"': '&quot;', "'": '&#39;'}[c]));
const LEVEL_NAMES = {fast: 'Fast', balanced: 'Balanced', high: 'High', maximum: 'Maximum'};
const label = (ctx, n) => ctx.info?.descriptors?.[n]?.label || n;
// app.js gives each measure a plain label and keeps the server's one in .tech; server sentences still use .tech
const named = (text, ctx) => Object.values(ctx.info?.descriptors || {}).reduce((t, d) => d.tech ? t.split(d.tech).join(d.label) : t, String(text));
const isStl = f => f.name.toLowerCase().endsWith('.stl');
const score = s => Number(s).toFixed(3);

// :where() has no weight, so the shared .card/.table/.muted/.dialog in index.html win where they exist
const CSS = `
.x-wrap { max-width: 1440px; margin: 0 auto; padding: 48px 60px 60px; }
.wide .x-wrap { max-width: none; margin: 0; padding: 0; }
.x-sub { margin-top: 10px; }
:where(.x-muted) { color: var(--soft); }
:where(.x-card) { padding: 20px 24px; border: 1px solid var(--line); border-radius: 6px; background: var(--panel); }
.x-box { margin-top: 24px; }
.x-scroll { overflow-x: auto; }
.x-table { width: 100%; border-collapse: collapse; table-layout: fixed; min-width: 640px; }
.x-table th { padding: 8px 10px 8px 0; font-size: 12px; font-weight: 400; text-align: left; color: var(--soft); border-bottom: 1px solid var(--soft); }
.x-table td { padding: 10px 10px 10px 0; text-align: left; vertical-align: top; border-bottom: 1px solid var(--line); overflow-wrap: anywhere; }
.x-link { display: block; max-width: 100%; padding: 0; border: 0; background: none; font: inherit; font-weight: 600; color: var(--ink); text-align: left; overflow-wrap: anywhere; cursor: pointer; }
.x-link:hover { text-decoration: underline; }
.x-click { cursor: pointer; }
.x-click:hover td { background: color-mix(in srgb, var(--wash) 45%, transparent); }
.x-more > td { background: color-mix(in srgb, var(--wash) 35%, var(--panel)); padding-left: 14px; }
.x-num { font-variant-numeric: tabular-nums; }
.x-good { color: var(--good); }
.x-bad { color: var(--spot-text); }
.x-drop { padding: 18px 20px; border: 1px dashed var(--soft); border-radius: 6px; }
.x-drop.x-over { border-color: var(--spot); background: var(--spot-bg); }
.x-pick { flex: 1; min-width: 160px; overflow-wrap: anywhere; }
.x-wrap [aria-disabled="true"] { opacity: .5; cursor: default; }
.x-track { height: 10px; margin-top: 16px; border-radius: 5px; background: var(--wash); overflow: hidden; }
.x-track i { display: block; height: 100%; width: 0; background: var(--spot); transition: width .4s; }
.x-msg { margin-top: 10px; }
.x-msg:empty { display: none; }
.x-empty { padding: 34px 0; text-align: center; color: var(--soft); }
.x-deck { display: grid; grid-template-columns: repeat(auto-fill, minmax(270px, 1fr)); gap: 20px; margin-top: 24px; }
.x-pc { display: grid; padding: 0; border: 0; border-radius: 6px; background: none; font: inherit; color: inherit; text-align: left; cursor: pointer; perspective: 1200px; }
.x-in { display: grid; transform-style: preserve-3d; transition: transform .5s cubic-bezier(.2,.8,.2,1); }
.x-pc[aria-pressed="true"] .x-in { transform: rotateY(180deg); }
.x-face { grid-area: 1 / 1; display: flex; flex-direction: column; padding: 18px 20px; border: 1px solid var(--line); border-radius: 6px; background: var(--panel); backface-visibility: hidden; transition: visibility .5s; }
.x-pc:hover .x-face { border-color: var(--soft); }
.x-face > *, .x-body > * { display: block; }
.x-back { transform: rotateY(180deg); visibility: hidden; }
.x-pc[aria-pressed="true"] .x-back { visibility: visible; }
.x-pc[aria-pressed="true"] .x-front { visibility: hidden; }
.x-name { font: 600 18px/24px var(--head, sans-serif); }
.x-two { display: grid !important; grid-template-columns: 1fr 1fr; gap: 10px; margin: 12px 0; }
.x-two span { display: block; text-align: center; font-size: 12px; line-height: 16px; color: var(--soft); }
.x-two img { display: block; width: 100%; height: 92px; margin-bottom: 4px; object-fit: contain; border-radius: 4px; background: #fff; }
.x-tags { margin-top: 10px; font-size: 12px; color: var(--soft); }
.x-turn { margin-top: auto; padding-top: 10px; font-size: 12px; color: var(--soft); }
.x-face b, .x-body b { margin-top: 10px; font-weight: 600; }
.x-contact { display: flex; gap: 24px; align-items: flex-start; flex-wrap: wrap; }
.x-contact img { width: 120px; border-radius: 6px; }
.x-contact dl { display: grid; grid-template-columns: 90px 1fr; gap: 6px 16px; margin: 14px 0 0; }
.x-contact dd { margin: 0; }
.x-contact a { color: var(--spot-text); }
.x-dlg { max-height: 85vh; overflow: auto; }
.x-dlg .row { margin-top: 18px; }
@media (max-width: 1240px) { .x-wrap { padding: 32px 36px 40px; } }
@media (prefers-reduced-motion: reduce) { .x-in, .x-face, .x-track i { transition: none; } }
@media print { .x-wrap, .x-wrap * { color: #000 !important; background: transparent !important; } .x-table { min-width: 0; } }
`;

function mount(el, html) {
  if (!document.getElementById('x-style')) {
    const s = document.createElement('style');
    s.id = 'x-style'; s.textContent = CSS;
    document.head.append(s);
  }
  if (!el) return null;
  // a fresh wrapper each time: listeners live on it and go when it goes
  el.innerHTML = `<div class="x-wrap">${html}</div>`;
  return el.firstChild;
}

// ---------- batch

// server row errors are technical ("d2: ValueError ..."); say what it means
function plainReason(err, ctx) {
  const e = String(err || '');
  if (/time(d)?[ -]?out/i.test(e)) return 'It took too long to measure.';
  if (/no (faces|triangles|surface|geometry|vertices)|zero[- ]area|(surface )?area is (0|zero)|degenerate|empty|no shape/i.test(e))
    return 'There is no shape in this file. Try exporting it again.';
  const m = e.match(/^(\w+): /);
  if (m && ctx.info?.descriptors?.[m[1]]) return `The ${m[1] === 'mts' ? 'wall thickness' : label(ctx, m[1]).toLowerCase()} measure failed on it.`;
  if (/load|parse|read|corrupt|truncat|invalid|not an? stl|unpack|decode|buffer|header/i.test(e))
    return 'This file could not be read. Export it again as STL.';
  return 'This file could not be measured.';
}

const whyShort = (h, ctx) => `${h.exact_match ? '<b class="x-good">Same file.</b> ' : ''}Matches on ${(h.top_descriptors || []).map(n => esc(label(ctx, n))).join(', ')}`;

async function droppedFiles(dt) {     // walks dropped folders too
  const out = [], walk = async en => {
    if (en.isFile) out.push(await new Promise((ok, no) => en.file(ok, no)));
    else if (en.isDirectory) { const rd = en.createReader(); let b; do { b = await new Promise((ok, no) => rd.readEntries(ok, no)); for (const x of b) await walk(x); } while (b.length); }
  };
  const ents = [...dt.items].map(i => i.webkitGetAsEntry?.()).filter(Boolean);
  if (!ents.length) return [...dt.files];
  for (const en of ents) await walk(en);
  return out;
}

function csv(batch, ctx) {
  const q = s => `"${String(s ?? '').replace(/"/g, '""')}"`;
  const lines = [['part', 'status', 'rank', 'match', 'similarity', 'top descriptors', 'matches on', 'differs in'].join(',')];
  for (const r of batch.rows) {
    if (!r.hits.length) lines.push([q(r.name), r.status, '', '', '', '', '', q(r.status === 'failed' ? plainReason(r.error, ctx) : r.error)].join(','));
    for (const h of r.hits) lines.push([q(r.name), r.status, h.rank, q(h.name), h.score.toFixed(4), q((h.top_descriptors || []).map(n => label(ctx, n)).join(', ')),
      q(named((h.reasons?.similar || []).join(' | '), ctx)), q(named((h.reasons?.different || []).join(' | '), ctx))].join(','));
  }
  return lines.join('\n');
}

export function openBatch(el, files, ctx) {
  const root = mount(el, `
    <h1 tabindex="-1">Search many parts</h1>
    <p class="x-sub muted x-muted">Search many parts at once. Each part gets its own matches and reasons.</p>
    <div class="card x-card x-box noprint">
      <div class="row x-drop" data-drop>
        <span class="x-pick" data-pick></span>
        <button type="button" class="btn" data-act="files">Choose files</button>
        <label class="field">Matches per part <input type="number" data-top min="1" max="50" value="5" style="width:84px"></label>
        <button type="button" class="btn main" data-act="search">Search all</button>
      </div>
      <input type="file" data-input accept=".stl" multiple hidden>
      <div class="x-track" data-track role="progressbar" aria-label="Batch progress" aria-valuemin="0" hidden><i></i></div>
      <p class="x-msg muted x-muted" data-msg role="status"></p>
    </div>
    <div class="card x-card x-box" data-out hidden>
      <div class="row">
        <h3 class="grow" data-title tabindex="-1"></h3>
        <button type="button" class="btn noprint" data-act="retry" hidden>Retry failed</button>
        <button type="button" class="btn noprint" data-act="csv">Export CSV</button>
        <button type="button" class="btn noprint" data-act="print">Print or save PDF</button>
      </div>
      <div class="x-scroll"><table class="table x-table"><thead><tr><th style="width:24%">Part</th><th style="width:9%">Status</th><th style="width:24%">Best match</th><th style="width:9%">Score</th><th>Why</th></tr></thead></table></div>
    </div>`);
  const q = s => root.querySelector(s);
  const table = q('table'), input = q('[data-input]'), go = q('[data-act=search]'), retry = q('[data-act=retry]');
  let picked = [], batch = null, job = null, timer = 0, stopped = false, busy = false, seq = 0, held = false;
  const open = new Set();
  const say = t => { q('[data-msg]').textContent = t; };
  const running = () => job?.state === 'running' && job.kind === 'batch';

  function pick(list, chosen = true) {
    picked = [...(list || [])].filter(isStl);
    q('[data-pick]').textContent = picked.length ? `${picked.length} STL ${picked.length === 1 ? 'file' : 'files'} selected`
      : chosen ? 'No .stl files in that selection. Drop STL files or a folder here.' : 'Drop STL files or a folder here.';
    sync();
  }
  function sync() { go.setAttribute('aria-disabled', !picked.length || busy || running()); }

  // one tbody per part, rewritten only when its content changes, so focus and scroll stay put
  function rowHtml(r, i) {
    const h = r.hits[0], more = open.has(i) && r.hits.length;
    const status = r.status === 'success' ? '<span class="x-good">Done</span>' : r.status === 'failed' ? '<span class="x-bad">Failed</span>' : `<span class="x-muted">${running() ? 'Waiting' : 'Not searched'}</span>`;
    return `<tr${r.hits.length ? ' class="x-click"' : ''}>
      <td>${r.hits.length ? `<button type="button" class="x-link" data-row="${i}" aria-expanded="${!!more}">${esc(r.name)}</button>` : esc(r.name)}</td>
      <td>${status}</td>
      <td>${h ? esc(h.name) : r.status === 'failed' ? esc(plainReason(r.error, ctx)) : ''}</td>
      <td class="x-num">${h ? score(h.score) : ''}</td>
      <td class="small">${h ? whyShort(h, ctx) : ''}</td></tr>` +
      (more ? `<tr class="x-more"><td colspan="5"><table class="table x-table">${r.hits.map(x => `<tr>
        <td class="x-num" style="width:40px">${x.rank}</td><td style="width:30%">${esc(x.name)}</td><td class="x-num" style="width:70px">${score(x.score)}</td>
        <td class="small"><b>${whyShort(x, ctx)}</b><br>${(x.reasons?.similar || []).map(t => esc(named(t, ctx))).join('<br>')}${x.reasons?.different?.length ? `<br><span class="x-bad">${x.reasons.different.map(t => esc(named(t, ctx))).join('<br>')}</span>` : ''}</td></tr>`).join('')}</table></td></tr>` : '');
  }

  function render() {
    q('[data-out]').hidden = !batch;
    if (!batch) return;
    const ok = batch.rows.filter(r => r.status === 'success').length, bad = batch.rows.filter(r => r.status === 'failed').length;
    q('[data-title]').textContent = `${batch.rows.length} parts · ${ok} searched${bad ? ` · ${bad} failed` : ''} · ${batch.db.name}${LEVEL_NAMES[batch.level] ? ` · ${LEVEL_NAMES[batch.level]} level` : ''}`;
    const had = document.activeElement;
    retry.hidden = ok === batch.rows.length || job?.state === 'running';
    retry.textContent = bad ? 'Retry failed' : 'Search the rest';
    if (had === retry && retry.hidden) q('[data-title]').focus({preventScroll: true});
    const bodies = () => [...table.tBodies];
    if (table.dataset.id !== batch.id) { bodies().forEach(b => b.remove()); table.dataset.id = batch.id; open.clear(); }
    batch.rows.forEach((r, i) => {
      const tb = bodies()[i] || table.createTBody(), html = rowHtml(r, i);
      if (tb.xHtml === html) return;
      const focused = tb.contains(document.activeElement);
      tb.innerHTML = tb.xHtml = html;
      if (focused) tb.querySelector('[data-row]')?.focus({preventScroll: true});
    });
  }

  async function refresh() {
    clearTimeout(timer);
    const n = ++seq, was = running();
    try {
      const st = await ctx.api('/api/status');
      const b = await ctx.api('/api/batch');
      if (stopped || n !== seq) return;          // a newer refresh has taken over
      job = st.job; batch = b;
    } catch (e) {
      if (stopped || n !== seq) return;
      if (!held) say(`Lost touch with the app: ${e.message}`);
      timer = setTimeout(refresh, 2000);
      return;
    }
    const track = q('[data-track]');
    track.hidden = !running();
    if (running()) {
      track.firstChild.style.width = job.total ? `${100 * job.done / job.total}%` : '0%';
      track.setAttribute('aria-valuemax', job.total); track.setAttribute('aria-valuenow', job.done);
      if (!held) say(`Searching ${job.done} of ${job.total} parts…`);
    } else if (was && !held) say(job.kind === 'batch' ? job.message : 'Batch finished.');   // a queued build may already have taken over
    sync();
    render();
    if (job.state === 'running') timer = setTimeout(refresh, 700);   // any job: retry appears when it ends
  }

  async function start(url, opts, sending) {
    if (busy) return;
    busy = true;
    sync();
    say(sending);
    try {
      await ctx.api(url, opts);
      say('Starting…');
      job = {state: 'running', kind: 'batch', done: 0, total: 0};
      await refresh();
    } catch (e) {                              // stays on screen until the next action
      held = true;
      say(/too large|413/i.test(e.message) ? 'Those files are too big to send at once. Choose fewer and try again.'
        : /failed to fetch|networkerror/i.test(e.message) ? 'The files could not be sent. Choose fewer and try again.' : e.message);
    }
    busy = false;
    sync();
  }

  root.addEventListener('click', e => {
    const act = e.target.closest('[data-act]')?.dataset.act;
    if (act) held = false;
    if (act === 'files') input.click();
    else if (act === 'search') {
      if (busy || running()) return;
      if (!picked.length) return say('Choose some STL files first.');
      const fd = new FormData();
      picked.forEach(f => fd.append('files', f, f.webkitRelativePath || f.name));
      fd.append('top_k', q('[data-top]').value || 5);
      const level = ctx.level?.();
      if (level) fd.append('level', level);
      start('/api/batch', {method: 'POST', body: fd}, 'Copying the files…');
    } else if (act === 'retry') start(`/api/batch/${encodeURIComponent(batch.id)}/retry`, {method: 'POST'}, 'Searching the parts that are left…');
    else if (act === 'csv') {
      const a = document.createElement('a');
      a.href = URL.createObjectURL(new Blob([csv(batch, ctx)], {type: 'text/csv'}));
      a.download = `cadfinder_batch_${batch.id}.csv`; a.click();
      setTimeout(() => URL.revokeObjectURL(a.href), 1000);
    } else if (act === 'print') print();
    else {
      const tr = e.target.closest('tr.x-click'), btn = tr?.querySelector('[data-row]');
      if (!btn) return;
      const i = +btn.dataset.row;
      open.has(i) ? open.delete(i) : open.add(i);
      render();
    }
  });
  input.addEventListener('change', () => { pick(input.files); input.value = ''; });
  const drop = q('[data-drop]');
  drop.addEventListener('dragover', e => { e.preventDefault(); e.stopPropagation(); drop.classList.add('x-over'); });
  drop.addEventListener('dragleave', () => drop.classList.remove('x-over'));
  drop.addEventListener('drop', async e => {
    e.preventDefault(); e.stopPropagation(); drop.classList.remove('x-over');
    pick(await droppedFiles(e.dataTransfer));
  });

  pick(files, !!files?.length);
  refresh();
  return () => { stopped = true; clearTimeout(timer); };
}

// ---------- history

export function openHistory(el, ctx) {
  const root = mount(el, `
    <div class="row"><h1 tabindex="-1" class="grow">History</h1><button type="button" class="btn" data-clear hidden>Clear history</button></div>
    <p class="x-sub muted x-muted">Your last 50 searches. Open one to see it again in full.</p>
    <p class="x-msg x-bad" data-msg role="status"></p>
    <div class="card x-card x-box x-scroll"><table class="table x-table"><thead><tr><th style="width:24%">Part</th><th>Library</th><th style="width:10%">Level</th><th style="width:22%">Best match</th><th style="width:8%">Score</th><th style="width:16%">When</th><th style="width:100px">Delete</th></tr></thead><tbody></tbody></table></div>`);
  const rows = root.querySelector('tbody'), clear = root.querySelector('[data-clear]'), msg = root.querySelector('[data-msg]');
  let stopped = false, seq = 0;

  async function load() {
    const list = await ctx.api('/api/history');
    if (stopped) return;
    clear.hidden = !list.length;
    rows.innerHTML = list.length ? list.map(h => `<tr class="x-click">
      <td><button type="button" class="x-link" data-h="${esc(h.id)}">${esc(h.query_name)}</button></td>
      <td>${esc(h.db?.name)}</td><td>${LEVEL_NAMES[h.level] || ''}</td><td>${esc(h.top || '')}</td>
      <td class="x-num">${h.score != null ? score(h.score) : ''}</td>
      <td class="small x-muted">${new Date(h.t * 1000).toLocaleString()}</td>
      <td><button type="button" class="btn" data-del="${esc(h.id)}" aria-label="Delete the search for ${esc(h.query_name)}">Delete</button></td></tr>`).join('')
      : '<tr><td colspan="7" class="x-empty">No searches yet.</td></tr>';
  }
  const fail = e => { msg.textContent = e.message; };

  async function act(e) {
    msg.textContent = '';
    const n = ++seq;                             // only the last click opens a search
    if (e.target.closest('[data-clear]')) {
      if (!confirm('Clear all search history?')) return;
      await ctx.api('/api/history', {method: 'DELETE'});
      await load();
      return root.querySelector('h1').focus();
    }
    const del = e.target.closest('[data-del]');
    if (del) {
      const i = [...rows.querySelectorAll('[data-del]')].indexOf(del);
      await ctx.api(`/api/history/${encodeURIComponent(del.dataset.del)}`, {method: 'DELETE'});
      await load();
      const left = rows.querySelectorAll('[data-del]');
      return (left[Math.min(i, left.length - 1)] || root.querySelector('h1')).focus();
    }
    const open = e.target.closest('tr')?.querySelector('[data-h]');
    if (!open) return;
    const rec = await ctx.api(`/api/history/${encodeURIComponent(open.dataset.h)}`);
    // saved before this work: no close, same or asked
    rec.close ??= true;
    rec.asked ??= rec.level;
    rec.hits.forEach(h => { h.same ??= h.exact_match; });
    if (!stopped && n === seq) ctx.openSearch(rec);
  }
  root.addEventListener('click', e => { act(e).catch(fail); });
  load().catch(fail);
  return () => { stopped = true; };
}

// ---------- help: measure cards and contact

function cardParts(n, d, ctx) {
  // the card texts call measures by their short codes (D1, PAF); use the plain names
  const codes = Object.fromEntries(Object.values(ctx.info.descriptors).filter(x => x.tech).map(x => [x.tech.split(' ')[0], x.label]));
  const re = Object.keys(codes).length && new RegExp(`\\b(${Object.keys(codes).join('|')})\\b`, 'g');
  const say = t => esc(re ? t.replace(re, c => codes[c]) : t);
  const fig = (side, text) => `<span><img src="/parts/${esc(n)}_${side}.png" alt="${esc(text)}" loading="lazy">${esc(text)}</span>`;
  return {
    front: `<span class="small x-muted">${d.tech && d.tech !== d.label ? `${esc(d.tech)} · ` : ''}${d.dim} numbers per part</span>
      <span class="x-two">${fig('a', d.a)}${fig('b', d.b)}</span>
      <span>Tells these two apart. Looks at ${esc(d.meaning)}.</span>
      <span class="x-tags">Used at ${d.levels.map(l => LEVEL_NAMES[l]).join(', ')}</span>`,
    back: `<b class="x-good">${esc(d.a)} against ${esc(d.b)}</b><span>${say(d.apart)}</span>
      <b class="x-bad">Why it exists</b><span>${say(d.why)}</span>
      <b>Blind spot</b><span>${say(d.blind)}</span>`,
  };
}

export function openHelp(el, ctx, topic) {
  const all = Object.entries(ctx.info?.descriptors || {});
  const dark = document.documentElement.dataset.theme === 'dark';
  const root = mount(el, `
    <h1 tabindex="-1">What the measures mean</h1>
    <p class="x-sub muted x-muted">CADFinder measures ${all.length || 13} separate things about a part's shape. Each card shows what one of
      them looks at, and what it cannot see. Click a card to turn it over.</p>
    <div class="x-deck">${all.map(([n, d]) => {
      const c = cardParts(n, d, ctx);
      return `<button type="button" class="x-pc" data-card="${esc(n)}" aria-pressed="false"><span class="x-in">
        <span class="x-face x-front"><span class="x-name">${esc(d.label)}</span>${c.front}<span class="x-turn">Click to see how</span></span>
        <span class="x-face x-back"><span class="x-name">${esc(d.label)}</span>${c.back}<span class="x-turn">Click to turn back</span></span>
      </span></button>`;
    }).join('')}</div>
    <div class="card x-card x-box" data-contact tabindex="-1">
      <h2>Contact and support</h2>
      <p class="x-sub muted x-muted">Questions, a part CADFinder gets wrong, or a feature you need: get in touch.</p>
      <div class="x-contact x-box">
        <img data-logo src="/${dark ? 'logo_light' : 'logo'}.png" alt="Parikalp Solutions Pvt Ltd">
        <div><h3>Parikalp Solutions Pvt Ltd</h3><p class="x-muted">We answer every message about CADFinder.</p>
          <dl><dt class="x-muted">Email</dt><dd><a href="mailto:support@parikalp.com">support@parikalp.com</a></dd>
            <dt class="x-muted">Website</dt><dd><a href="https://parikalp.com" target="_blank" rel="noopener">parikalp.com</a></dd></dl></div>
      </div>
    </div>`);
  const flip = c => c.setAttribute('aria-pressed', c.getAttribute('aria-pressed') !== 'true');
  root.addEventListener('click', e => { const c = e.target.closest('[data-card]'); if (c) flip(c); });
  const theme = new MutationObserver(() => {
    root.querySelector('[data-logo]').src = `/${document.documentElement.dataset.theme === 'dark' ? 'logo_light' : 'logo'}.png`;
  });
  theme.observe(document.documentElement, {attributeFilter: ['data-theme']});
  let timer = 0;
  if (topic) timer = setTimeout(() => {          // after the app has moved focus to the heading
    const t = topic === 'contact' ? root.querySelector('[data-contact]') : root.querySelector(`[data-card="${CSS_ID(topic)}"]`);
    if (!t) return;
    if (t.dataset.card) t.setAttribute('aria-pressed', 'true');
    t.scrollIntoView({block: 'center'});
    t.focus({preventScroll: true});
  });
  return () => { theme.disconnect(); clearTimeout(timer); };
}
const CSS_ID = s => window.CSS.escape(s);      // `CSS` here is the stylesheet text above

export function measureCard(name, ctx) {
  const d = ctx.info?.descriptors?.[name];
  if (!d) return;
  mount(null);                                   // styles only
  document.querySelector('dialog.x-dlg')?.close();
  const dlg = document.createElement('dialog'), c = cardParts(name, d, ctx);
  dlg.className = 'dialog x-dlg';
  dlg.setAttribute('aria-labelledby', 'x-dlg-head');
  dlg.innerHTML = `<h2 id="x-dlg-head">${esc(d.label)}</h2><div class="x-body">${c.front}${c.back}</div>
    <div class="row"><button type="button" class="btn main" data-close autofocus>Close</button>
      <button type="button" class="btn" data-all>All measures</button></div>`;
  dlg.addEventListener('click', e => {
    if (e.target.closest('[data-close]') || e.target === dlg && outside(e, dlg)) dlg.close();
    else if (e.target.closest('[data-all]')) { dlg.close(); ctx.go('help'); }
  });
  const leave = () => dlg.close();
  addEventListener('hashchange', leave);
  dlg.addEventListener('close', () => { removeEventListener('hashchange', leave); dlg.remove(); });
  document.body.append(dlg);
  dlg.showModal();
}
function outside(e, dlg) {                       // a click on the dimmed backdrop, not the padding
  const r = dlg.getBoundingClientRect();
  return e.clientX < r.left || e.clientX > r.right || e.clientY < r.top || e.clientY > r.bottom;
}
