const $ = (s, el = document) => el.querySelector(s);
const last = a => a[a.length - 1];
const fmt = v => { const a = Math.abs(v); if (!a) return '0'; if (a >= 1e4) return Math.round(v).toLocaleString('en'); if (a >= 100) return v.toFixed(0); if (a >= 10) return v.toFixed(1); if (a >= .01) return String(+v.toPrecision(3)); return v.toExponential(1); };
const pct = v => (v * 100).toFixed(1) + '%';
const int = v => Math.round(v).toLocaleString('en');
const esc = s => String(s).replace(/[&<>"]/g, c => ({ '&': '&amp;', '<': '&lt;', '>': '&gt;', '"': '&quot;' })[c]);
const nearest = (xs, x) => { let lo = 0, hi = xs.length - 1; while (hi - lo > 1) { const mid = lo + hi >> 1; xs[mid] < x ? lo = mid : hi = mid; } return x - xs[lo] <= xs[hi] - x ? lo : hi; };
const ago = s => s < 5 ? 'a moment' : s < 90 ? `${Math.round(s)} s` : s < 5400 ? `${Math.round(s / 60)} min` : s < 129600 ? `${Math.round(s / 3600)} h` : `${Math.round(s / 86400)} d`;
const statusText = r => ({ finished: `finished ${ago(r.age)} ago`, running: 'running', stale: `stale for ${ago(r.age)}` })[r.status];
const xy = (run, k) => run.series[k] || [[], []];
const flatten = (o, prefix = '') => Object.entries(o).flatMap(([k, v]) => v && typeof v === 'object' && !Array.isArray(v) ? flatten(v, prefix + k + '.') : [[prefix + k, JSON.stringify(v)]]);

const curve = { loss: { k: 'loss', name: 'Loss', log: true, f: fmt }, emb_std: { k: 'emb_std', name: 'Embedding std', full: 'Embedding standard deviation', f: fmt }, emb_rank: { k: 'emb_rank', name: 'Effective rank', f: fmt } };
// each kind of model has its own columns; a scalar column is one end-of-run number from a result file
const KINDS = {
  image: { name: 'Image models', cols: [curve.loss, { k: 'probe_acc', name: 'Online probe', full: 'Online probe accuracy', f: pct }, { k: 'knn_acc', name: 'kNN accuracy', f: pct }, curve.emb_std, curve.emb_rank] },
  world: { name: 'World models', cols: [curve.loss, { k: 'prediction_loss', name: 'Prediction loss', log: true, f: fmt }, curve.emb_std, curve.emb_rank,
    { k: 'state_r2', name: 'State probe R²', f: v => v.toFixed(3), scalar: r => r.results.state_probe?.r2 }, { k: 'plan', name: 'Planning success', f: v => Math.round(v * 100) + '%', scalar: r => r.results.plan?.success_rate }] },
};
// the charts of a run's own page, in this order; any other logged key follows under its own name
const SHEET = [
  { k: 'loss', title: 'Loss', log: true }, { k: 'probe_acc', title: 'Online probe accuracy', f: pct }, { k: 'knn_acc', title: 'kNN accuracy', f: pct },
  { k: 'emb_std', title: 'Embedding std, mean' }, { k: 'emb_rank', title: 'Effective rank' }, { k: 'emb_std_min', title: 'Embedding std, min' },
  { k: 'prediction_loss', title: 'Prediction loss', log: true }, { k: 'regularizer_loss', title: 'Regulariser loss', log: true }, { k: 'probe_loss', title: 'Online probe loss', log: true },
  { k: 'lr', title: 'Learning rate', f: v => v.toExponential(1) }, { k: 'wd', title: 'Weight decay' },
];
// the headline number of each kind of result file
const RESULTS = { knn: ['kNN accuracy', 'accuracy', pct], linear: ['Linear probe', 'accuracy', pct], plan: ['Planning success', 'success_rate', pct], state_probe: ['State probe R\u00b2', 'r2', v => v.toFixed(3)] };

function ticks(lo, hi, n = 5) {
  const raw = (hi - lo || Math.abs(hi) || 1) / n, p = 10 ** Math.floor(Math.log10(raw)), s = [1, 2, 2.5, 5, 10].find(m => m * p >= raw) * p, out = [];
  for (let v = Math.ceil(lo / s) * s; v <= hi + 1e-12; v += s) out.push(+v.toPrecision(12));
  return out;
}
function logTicks(lo, hi) {
  const out = [];
  for (let e = Math.floor(Math.log10(lo)); e <= Math.ceil(Math.log10(hi)); e++) for (const m of [1, 2, 5]) out.push(+(m * 10 ** e).toPrecision(1));
  return out.filter(v => v >= lo && v <= hi);
}
const tickFmt = (v, f) => f === pct ? Math.round(v * 100) + '%' : v && Math.abs(v) < .01 ? v.toExponential(1).replace('.0e', 'e') : String(+v.toPrecision(3));
// a log scale only when every value is positive
const canLog = (c, ys) => !!c.log && ys.every(v => v > 0);
function domain(ys, log) {
  const lo = Math.min(...ys), hi = Math.max(...ys), pad = (hi - lo || Math.abs(hi) || 1) * .05;
  return log ? [lo / 1.08, hi * 1.08] : [lo - pad, hi + pad];
}

// o: {x, y, title?, dom?, log?, xmax, h, axes?, f, link, label}
function chart(host, o) {
  const has = o.x.length > 0, F = o.log ? Math.log10 : v => v, [d0, d1] = o.dom || (has ? domain(o.y, o.log) : [0, 1]);
  const X = v => v / o.xmax * 1000, Y = v => 96 - (F(v) - F(d0)) / (F(d1) - F(d0) || 1) * 92;
  const yt = o.axes && has ? (o.log ? logTicks(d0, d1) : ticks(d0, d1)) : [], xt = o.axes ? ticks(0, o.xmax, 4) : [];
  const xl = v => o.xmax >= 1e4 && v ? +(v / 1e3).toPrecision(3) + 'k' : String(v);
  host.classList.add('chart'); host.classList.toggle('axes', !!o.axes);
  host.innerHTML = `<div class="ch-head">${o.title ? `<span class="caps">${esc(o.title)}</span>` : ''}<span class="val"></span></div>
    <div class="plot" data-xmax="${o.xmax}" style="height:${o.h}px" role="img" aria-label="${esc(o.label)}">
      ${yt.map(v => `<span class="yt num">${tickFmt(v, o.f)}</span>`).join('')}
      <svg viewBox="0 0 1000 100" preserveAspectRatio="none" aria-hidden="true">
        ${yt.map(v => `<line class="gl" x1="0" x2="1000" y1="${Y(v)}" y2="${Y(v)}"/>`).join('')}
        ${o.axes ? `<line class="gl base" x1="0" x2="1000" y1="100" y2="100"/>` : ''}
        <path class="ln" d="${o.x.map((v, i) => (i ? 'L' : 'M') + X(v).toFixed(1) + ',' + Y(o.y[i]).toFixed(2)).join('')}"/>
      </svg>
      <i class="xh" hidden></i><i class="dot" hidden></i>
    </div>
    ${o.axes ? `<div class="xt">${xt.map(v => `<span class="num" style="left:${X(v) / 10}%">${xl(v)}</span>`).join('')}</div>` : ''}`;
  host.querySelectorAll('.yt').forEach((e, i) => e.style.top = Y(yt[i]) + '%');
  const val = $('.val', host), xh = $('.xh', host), dot = $('.dot', host), gap = o.x.length > 1 ? o.x[1] - o.x[0] : 0;
  const set = at => {
    const x = at == null ? null : at * o.xmax;
    xh.hidden = x == null; if (x != null) xh.style.left = at * 100 + '%';
    if (!has) { val.textContent = 'none'; val.classList.add('miss'); return; }
    const i = x == null ? o.x.length - 1 : nearest(o.x, x), reached = x == null || x <= last(o.x) + gap / 2;
    dot.hidden = x == null || !reached;
    if (!dot.hidden) { dot.style.left = X(o.x[i]) / 10 + '%'; dot.style.top = Y(o.y[i]) + '%'; }
    val.classList.toggle('miss', !reached); val.textContent = reached ? o.f(o.y[i]) : 'not reached';
  };
  o.link.charts.push(set); set(o.link.x);
}

// one cursor shared by every chart inside box: hover, arrow keys, Home, End, Escape.
// It is a fraction of the chart width; the step it reads out is on the scale of the chart last pointed at.
function link(box, onset) {
  const L = { charts: [], x: null, xmax: 1, step() { return this.x == null ? null : Math.round(this.x * this.xmax); }, set(x) { this.x = x; this.charts.forEach(c => c(x)); onset && onset(this.step()); } };
  box.addEventListener('pointermove', e => {
    const p = e.target.closest('.plot'); if (!p) return;
    const b = p.getBoundingClientRect(), x = Math.min(1, Math.max(0, Math.round((e.clientX - b.left) / b.width * 400) / 400));
    L.xmax = +p.dataset.xmax;
    if (x !== L.x) L.set(x);
  });
  box.addEventListener('pointerleave', () => L.set(null));
  box.addEventListener('keydown', e => {
    if (e.target !== box) return;
    const d = { ArrowLeft: -1, ArrowRight: 1 }[e.key];
    if (e.key === 'Escape') L.set(null);
    else if (e.key === 'Home' || e.key === 'End') { e.preventDefault(); L.set(e.key === 'Home' ? 0 : 1); }
    else if (d) { e.preventDefault(); L.set(Math.min(1, Math.max(0, (L.x ?? 1) + d / 400 * (e.shiftKey ? 20 : 1)))); }
    else return;
    $('#live').textContent = L.x == null ? 'Cursor cleared' : `step ${int(L.step())}`;
  });
  return L;
}

const progress = r => r.status === 'finished' || !r.epoch || !r.epochs ? '' : `<div class="prog"><b aria-hidden="true"><i style="width:${r.epoch / r.epochs * 100}%"></i></b><span class="num">epoch ${int(r.epoch)} of ${int(r.epochs)}</span></div>`;

function renderWall(el, { root, runs }) {
  if (!runs.length) { el.innerHTML = `<div class="title"><h1>Runs</h1></div><p class="muted">No runs in ${esc(root)}</p>`; return; }
  // runs of one method share an x-scale, so a shorter line is a run that has not got as far
  const rows = [], xmax = variant => Math.max(1, ...runs.filter(r => r.variant === variant).map(r => r.step || 0));
  const section = kind => {
    const K = KINDS[kind], mine = runs.filter(r => r.kind === kind);
    if (!mine.length) return '';
    let h = `<div class="hd" style="grid-row:1;grid-column:1"><span class="caps">${K.name}</span></div>`, row = 2;
    K.cols.forEach((c, i) => h += `<div class="hd" style="grid-row:1;grid-column:${i + 2}"><span class="caps">${c.name}</span></div>`);
    for (const variant of [...new Set(mine.map(r => r.variant))]) {
      h += `<div class="gh" style="grid-row:${row++};grid-column:1/-1"><span class="caps">${esc(variant)}</span></div>`;
      for (const r of mine.filter(r => r.variant === variant)) {
        const idx = rows.push(r) - 1;
        h += `<div class="lab" style="grid-row:${row};grid-column:1"><a class="name" href="#run/${encodeURIComponent(r.name)}">${esc(r.name)}</a><div class="st">${statusText(r)}</div>${progress(r)}</div>`;
        if (r.step == null) h += `<div class="emptyrow" style="grid-row:${row};grid-column:2/-1">No metrics yet</div>`;
        else K.cols.forEach((c, i) => h += `<div class="cell" data-i="${idx}" data-kind="${kind}" data-c="${i}" style="grid-row:${row};grid-column:${i + 2}"></div>`);
        row++;
      }
    }
    return `<div class="wall" style="grid-template-columns:var(--label-w) repeat(${K.cols.length}, minmax(0,1fr))">${h}</div>`;
  };
  el.innerHTML = `<div class="title"><h1>Runs</h1><span class="grow"></span><span class="hstep"><span class="caps">Step</span><span class="val num" id="stepv">latest</span></span></div>
    <div class="walls" tabindex="0" aria-label="Run matrix. Left and right arrow keys move one step cursor through every chart; Escape clears it.">${Object.keys(KINDS).map(section).join('')}</div>`;

  const L = link($('.walls', el), x => $('#stepv', el).textContent = x == null ? 'latest' : int(x));
  L.xmax = Math.max(...runs.map(r => xmax(r.variant)));
  // one y-scale per column within a kind, shared by every row so the eye can compare down it
  const scales = {}, scale = (kind, c) => scales[kind + c.k] ||= (() => {
    const ys = runs.filter(r => r.kind === kind).flatMap(r => xy(r, c.k)[1]), log = canLog(c, ys);
    return { log, dom: ys.length ? domain(ys, log) : [0, 1] };
  })();
  for (const cell of el.querySelectorAll('.cell')) {
    const r = rows[cell.dataset.i], kind = cell.dataset.kind, c = KINDS[kind].cols[cell.dataset.c];
    if (c.scalar) {
      const v = c.scalar(r);
      cell.innerHTML = `<div class="ch-head"><span class="val${v == null ? ' miss' : ''}">${v == null ? 'none' : c.f(v)}</span></div>`;
      continue;
    }
    const [x, y] = xy(r, c.k);
    chart(cell, { x, y, ...scale(kind, c), xmax: xmax(r.variant), h: 34, f: c.f, link: L, label: `${c.full || c.name} for ${r.name}, last value ${y.length ? c.f(last(y)) : 'none'}` });
  }
}

function renderRun(el, r) {
  const cfg = r.config, meta = r.meta, reg = cfg.loss?.regularizer;
  const facts = [['Method', [r.variant, reg].filter(Boolean).join(', ')], ['Dataset', cfg.data?.dataset ?? cfg.data?.path?.split('/').pop()], ['Seed', r.seed], ['Device', meta.device_name ?? meta.device],
    ['Commit', meta.git_commit && meta.git_commit.slice(0, 7) + (meta.git_dirty ? ', with local changes' : '')], ['Started', meta.time?.slice(0, 16).replace('T', ' ')],
    ['Steps per second', r.steps_per_second && fmt(r.steps_per_second)],
    ...Object.entries(RESULTS).filter(([kind, [, m]]) => typeof r.results[kind]?.[m] === 'number').map(([kind, [label, m, f]]) => [label, f(r.results[kind][m])])];
  el.innerHTML = `<a class="back" href="#runs">All runs</a>
    <div class="runhead"><div><h1>${esc(r.name)}</h1><p id="status"></p></div><div><div class="big num" id="step"></div><div class="of" id="of"></div></div></div>
    <div class="sheet" tabindex="0" aria-label="Charts for ${esc(r.name)}. Arrow keys move one step cursor through every chart." id="sheet"></div>
    <div class="sec"><span class="caps">Run</span><dl class="facts">${facts.filter(([, v]) => v != null && v !== '').map(([k, v]) => `<div><dt>${esc(k)}</dt><dd>${esc(v)}</dd></div>`).join('')}</dl></div>
    <div class="sec" id="media" hidden><span class="caps">Latest media</span><div class="media"></div></div>
    <div class="sec"><span class="caps">Config</span><dl class="cfg">${flatten(cfg).map(([k, v]) => `<div><dt>${esc(k)}</dt><dd>${esc(v)}</dd></div>`).join('')}</dl></div>`;
  const sheet = $('#sheet', el), L = link(sheet);
  const head = () => {
    $('#status', el).textContent = statusText(r) + (r.seed == null ? '' : `, seed ${r.seed}`);
    $('#step', el).textContent = r.step == null ? '' : int(r.step);
    $('#of', el).textContent = r.step == null ? '' : r.status !== 'finished' && r.epoch && r.epochs ? `steps, epoch ${int(r.epoch)} of ${int(r.epochs)}` : 'steps';
  };
  const draw = () => {
    head();
    const keys = Object.keys(r.series).filter(k => k !== 'epoch' && !k.endsWith('/epoch'));
    const list = [...SHEET.filter(c => keys.includes(c.k)), ...keys.filter(k => !SHEET.some(c => c.k === k)).sort().map(k => ({ k, title: k }))];
    L.charts = []; L.xmax = Math.max(1, r.step || 0);
    if (!list.length) { sheet.innerHTML = '<p class="muted">No metrics yet</p>'; return; }
    // the chart elements are kept between draws so a live update never moves the page
    for (const p of sheet.querySelectorAll(':scope > p')) p.remove();
    for (const c of list) {
      const host = $(`[data-k="${CSS.escape(c.k)}"]`, sheet) || sheet.appendChild(document.createElement('div')), [x, y] = r.series[c.k], f = c.f || fmt;
      host.dataset.k = c.k;
      chart(host, { title: c.title, x, y, log: canLog(c, y), xmax: L.xmax, h: 150, axes: true, f, link: L, label: `${c.title}, ${x.length} points, last ${f(last(y))}` });
    }
  };
  draw();
  let shown = '';
  const media = list => {
    const key = JSON.stringify(list); if (key === shown) return; shown = key;
    const src = m => `/api/runs/${encodeURIComponent(r.name)}/file/${m.path.split('/').map(encodeURIComponent).join('/')}`;
    $('#media', el).hidden = !list.length;
    $('#media .media', el).innerHTML = list.map(m => `<figure>${m.path.endsWith('.mp4') ? `<video src="${src(m)}" controls loop muted playsinline></video>` : `<img src="${src(m)}" alt="${esc(m.caption || m.kind)}">`}<figcaption>${esc(m.caption || m.kind)}, step ${int(m.step)}</figcaption></figure>`).join('');
  };
  media(r.media);

  const es = new EventSource(`/api/runs/${encodeURIComponent(r.name)}/stream?offset=${r.offset}`);
  es.onmessage = e => {
    for (const { step, ...rest } of JSON.parse(e.data)) {
      r.step = Math.max(r.step ?? 0, step);
      for (const [k, v] of Object.entries(rest)) { const s = r.series[k] ||= [[], []]; s[0].push(step); s[1].push(v); }
    }
    // a page left open on a long run keeps every second point once a series passes 4000
    for (const s of Object.values(r.series)) if (s[0].length > 4000) { const n = s[0].length - 1, keep = (_, i) => i % 2 === n % 2; s[0] = s[0].filter(keep); s[1] = s[1].filter(keep); }
    draw();
  };
  es.addEventListener('status', e => { Object.assign(r, JSON.parse(e.data), { age: 0 }); head(); });
  es.addEventListener('media', e => media(JSON.parse(e.data)));
  es.addEventListener('reset', () => { es.close(); route(); });
  return () => es.close();
}

let leave = null;
async function route() {
  leave?.(); leave = null;
  const [page, arg] = (location.hash.slice(1) || 'runs').split('/'), el = $('#main'), here = location.hash;
  const get = async url => { const res = await fetch(url); return res.ok ? res.text() : null; };
  if (page === 'run' && arg) {
    const name = decodeURIComponent(arg), text = await get(`/api/runs/${encodeURIComponent(name)}`);
    if (location.hash !== here) return;
    document.title = `${name}, jepa-playground`;
    if (text) leave = renderRun(el, JSON.parse(text));
    else el.innerHTML = `<a class="back" href="#runs">All runs</a><p class="muted">No run named ${esc(name)}</p>`;
    return;
  }
  document.title = 'Runs, jepa-playground';
  let shown = null;
  const load = async () => {
    const text = await get('/api/runs').catch(() => null);
    if (location.hash !== here || !text) return;
    // ages tick on every load, so compare what is drawn apart from them
    const data = JSON.parse(text), key = JSON.stringify(data.runs.map(r => ({ ...r, age: statusText(r) })));
    if (key === shown) return;
    shown = key;
    const focused = document.activeElement?.classList.contains('walls');
    renderWall(el, data);
    if (focused) $('.walls', el)?.focus();
  };
  const timer = setInterval(load, 5000);
  leave = () => clearInterval(timer);
  await load();
}
addEventListener('hashchange', route);

function setTheme(t) {
  t === 'system' ? delete document.documentElement.dataset.theme : document.documentElement.dataset.theme = t;
  document.querySelectorAll('.theme button').forEach(b => b.setAttribute('aria-pressed', b.dataset.t === t));
  localStorage.theme = t;
}
$('.theme').onclick = e => e.target.dataset.t && setTheme(e.target.dataset.t);
const asked = new URLSearchParams(location.search).get('theme') || localStorage.theme;
setTheme(['light', 'dark'].includes(asked) ? asked : 'system');
route();
