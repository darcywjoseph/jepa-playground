const $ = (s, el = document) => el.querySelector(s);
const last = a => a[a.length - 1];
const fmt = v => { const a = Math.abs(v); if (!a) return '0'; if (a >= 1e4) return Math.round(v).toLocaleString('en'); if (a >= 100) return v.toFixed(0); if (a >= 10) return v.toFixed(1); if (a >= .01) return String(+v.toPrecision(3)); return v.toExponential(1); };
const pct = v => (v * 100).toFixed(1) + '%';
const int = v => Math.round(v).toLocaleString('en');
const esc = s => String(s).replace(/[&<>"]/g, c => ({ '&': '&amp;', '<': '&lt;', '>': '&gt;', '"': '&quot;' })[c]);
const nearest = (xs, x) => { let lo = 0, hi = xs.length - 1; while (hi - lo > 1) { const mid = lo + hi >> 1; xs[mid] < x ? lo = mid : hi = mid; } return x - xs[lo] <= xs[hi] - x ? lo : hi; };
const ago = s => s < 5 ? 'a moment' : s < 90 ? `${Math.round(s)} s` : s < 5400 ? `${Math.round(s / 60)} min` : s < 129600 ? `${Math.round(s / 3600)} h` : `${Math.round(s / 86400)} d`;
const statusText = r => ({ finished: `finished ${ago(r.age)} ago`, running: 'running', stale: `stale for ${ago(r.age)}` })[r.status];
const fileUrl = (name, path) => `/api/runs/${encodeURIComponent(name)}/file/${path.split('/').map(encodeURIComponent).join('/')}`;
const xy = (run, k) => run.series[k] || [[], []];
const flatten = (o, prefix = '') => Object.entries(o).flatMap(([k, v]) => v && typeof v === 'object' && !Array.isArray(v) ? flatten(v, prefix + k + '.') : [[prefix + k, JSON.stringify(v)]]);

const curve = { loss: { k: 'loss', name: 'Loss', log: true, f: fmt }, emb_std: { k: 'emb_std', name: 'Embedding std', full: 'Embedding standard deviation', f: fmt }, emb_rank: { k: 'emb_rank', name: 'Effective rank', f: fmt } };
// each kind of model has its own columns; a scalar column is one end-of-run number from a result file
const KINDS = {
  image: { name: 'Representation models', cols: [curve.loss, { k: 'probe_acc', name: 'Online probe', full: 'Online probe accuracy', f: pct }, { k: 'knn_acc', name: 'kNN accuracy', f: pct }, curve.emb_std, curve.emb_rank] },
  world: { name: 'Action-conditioned models', cols: [curve.loss, { k: 'prediction_loss', name: 'Prediction loss', log: true, f: fmt }, curve.emb_std, curve.emb_rank,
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

// the index of the point of xs that a cursor at x reads, or -1 past the end of the line; no cursor reads the last
const reach = (xs, x) => x == null ? xs.length - 1 : x > last(xs) + (xs.length > 1 ? xs[1] - xs[0] : 0) / 2 ? -1 : nearest(xs, x);
// the mean of several runs' lines on the steps of the longest, with a band one standard deviation either side; the longest is the one that got furthest
function meanBand(lines) {
  const x = lines.reduce((a, l) => (last(l[0]) ?? -1) > (last(a) ?? -1) ? l[0] : a, []), y = [], lo = [], hi = [];
  for (const step of x) {
    const v = lines.map(l => l[1][l[0].length ? reach(l[0], step) : -1]).filter(n => n != null), mu = v.reduce((a, n) => a + n, 0) / v.length;
    const sd = v.length > 1 ? Math.sqrt(v.reduce((a, n) => a + (n - mu) ** 2, 0) / (v.length - 1)) : 0;
    y.push(mu); lo.push(mu - sd); hi.push(mu + sd);
  }
  return { x, y, lo, hi };
}

// o: {series: [{name, x, y, lo?, hi?, color?}], title?, dom?, log?, xmax, h, axes?, f, link, label}
function chart(host, o) {
  const series = o.series.filter(s => s.x.length), has = series.length > 0, multi = o.series.length > 1;
  const [d0, d1] = o.dom || (has ? domain(series.flatMap(s => [...s.y, ...s.lo || [], ...s.hi || []]).filter(v => !o.log || v > 0), o.log) : [0, 1]);
  // on a log scale a band that reaches zero or below stops at the bottom of the chart
  const F = o.log ? v => Math.log10(Math.max(v, d0)) : v => v;
  const X = v => v / o.xmax * 1000, Y = v => 96 - (F(v) - F(d0)) / (F(d1) - F(d0) || 1) * 92;
  const path = (x, y) => x.map((v, i) => (i ? 'L' : 'M') + X(v).toFixed(1) + ',' + Y(y[i]).toFixed(2)).join('');
  const yt = o.axes && has ? (o.log ? logTicks(d0, d1) : ticks(d0, d1)) : [], xt = o.axes ? ticks(0, o.xmax, 4) : [];
  const xl = v => o.xmax >= 1e4 && v ? +(v / 1e3).toPrecision(3) + 'k' : String(v);
  host.classList.add('chart'); host.classList.toggle('axes', !!o.axes);
  host.innerHTML = `<div class="ch-head">${o.title ? `<span class="caps">${esc(o.title)}</span>` : ''}<span class="val"></span></div>
    <div class="plot" data-xmax="${o.xmax}" style="height:${o.h}px" role="img" aria-label="${esc(o.label)}">
      ${yt.map(v => `<span class="yt num">${tickFmt(v, o.f)}</span>`).join('')}
      <svg viewBox="0 0 1000 100" preserveAspectRatio="none" aria-hidden="true">
        ${yt.map(v => `<line class="gl" x1="0" x2="1000" y1="${Y(v)}" y2="${Y(v)}"/>`).join('')}
        ${o.axes ? `<line class="gl base" x1="0" x2="1000" y1="100" y2="100"/>` : ''}
        ${series.map(s => s.lo ? `<path class="band" style="fill:${s.color || 'var(--spark)'}" d="${path(s.x, s.hi)}L${path(s.x.toReversed(), s.lo.toReversed()).slice(1)}Z"/>` : '').join('')}
        ${series.map(s => `<path class="ln"${s.color ? ` style="stroke:${s.color}"` : ''} d="${path(s.x, s.y)}"/>`).join('')}
      </svg>
      <i class="xh" hidden></i>${series.map(s => `<i class="dot" hidden${s.color ? ` style="background:${s.color}"` : ''}></i>`).join('')}
      ${multi ? '<div class="tip" hidden></div>' : ''}
    </div>
    ${o.axes ? `<div class="xt">${xt.map(v => `<span class="num" style="left:${X(v) / 10}%">${xl(v)}</span>`).join('')}</div>` : ''}`;
  host.querySelectorAll('.yt').forEach((e, i) => e.style.top = Y(yt[i]) + '%');
  const val = $('.val', host), xh = $('.xh', host), dots = host.querySelectorAll('.dot'), tip = $('.tip', host);
  const set = at => {
    const x = at == null ? null : at * o.xmax, at_ = series.map(s => reach(s.x, x));
    // the line stands on the point it reads, the nearest of any series, so it never sits beside its dot.
    const read = series.flatMap((s, n) => at_[n] < 0 ? [] : [s.x[at_[n]]]).sort((a, b) => Math.abs(a - x) - Math.abs(b - x))[0];
    xh.hidden = x == null; if (x != null) xh.style.left = (read == null ? at * 100 : X(read) / 10) + '%';
    series.forEach((s, n) => {
      const i = at_[n], dot = dots[n]; dot.hidden = x == null || i < 0;
      if (!dot.hidden) { dot.style.left = X(s.x[i]) / 10 + '%'; dot.style.top = Y(s.y[i]) + '%'; }
    });
    if (multi) {
      val.textContent = x == null ? '' : `step ${int(x)}`;
      tip.hidden = x == null || !has;
      if (tip.hidden) return;
      tip.innerHTML = series.map((s, n) => `<div><i class="key" style="background:${s.color}"></i><b>${at_[n] < 0 ? 'not reached' : o.f(s.y[at_[n]])}</b><span>${esc(s.name)}</span></div>`).join('');
      tip.style.left = at > .56 ? '' : `calc(${at * 100}% + 12px)`; tip.style.right = at > .56 ? `calc(${100 - at * 100}% + 12px)` : '';
    } else if (!has) { val.textContent = 'none'; val.classList.add('miss'); }
    else { val.classList.toggle('miss', at_[0] < 0); val.textContent = at_[0] < 0 ? 'not reached' : o.f(series[0].y[at_[0]]); }
  };
  o.link.charts.push(set); set(o.link.x ?? o.link.rest);
}

// one cursor shared by every chart inside box: hover, arrow keys, Home, End, Escape.
// It is a fraction of the chart width; the step it reads out is on the scale of the chart last pointed at.
// `rest` is where the cursor sits when nothing points at a chart, and `word` what it counts.
function link(box, onset, word = 'step') {
  const L = { charts: [], x: null, rest: null, xmax: 1, step() { return this.x == null ? null : Math.round(this.x * this.xmax); }, set(x) { this.x = x; this.charts.forEach(c => c(x ?? this.rest)); onset && onset(this.step()); } };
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
    $('#live').textContent = L.x == null ? 'Cursor cleared' : `${word} ${int(L.step())}`;
  });
  return L;
}

const progress = r => r.status === 'finished' || !r.epoch || !r.epochs ? '' : `<div class="prog"><b aria-hidden="true"><i style="width:${r.epoch / r.epochs * 100}%"></i></b><span class="num">epoch ${int(r.epoch)} of ${int(r.epochs)}</span></div>`;

// what Compare shows; it lasts until the page is reloaded
const S = { kind: 'image', metric: { image: 'probe_acc', world: 'loss' }, avg: true, off: new Set(), fold: false };
const COLORS = 6;
const prefix = names => { let p = names[0]; for (const n of names) while (!n.startsWith(p)) p = p.slice(0, -1); return p.replace(/[_.-]+$/, '') || names[0]; };
const mean = v => v.length ? v.reduce((a, b) => a + b) / v.length : null;

// the Runs screen, and with cmp the Compare screen: the same matrix with one column opened into an overlay
function renderWall(el, data, cmp) {
  const { root, runs, results } = data, live = r => r.step != null;
  if (!runs.length) { el.innerHTML = `<div class="title"><h1>${cmp ? 'Compare' : 'Runs'}</h1></div><p class="muted">No runs in ${esc(root)}</p>`; return; }
  const kinds = Object.keys(KINDS).filter(k => runs.some(r => r.kind === k));
  if (cmp && !kinds.includes(S.kind)) S.kind = kinds[0];
  // a colour belongs to a group of seeds for as long as the group exists, whatever is selected
  const color = r => { const i = [...new Set(runs.filter(o => o.kind === r.kind && live(o)).map(o => o.group))].indexOf(r.group); return i >= 0 && i < COLORS ? `var(--s${i + 1})` : 'var(--ink-3)'; };
  const folded = runs.some(r => live(r) && runs.some(o => o !== r && live(o) && o.group === r.group));
  const rows = [];
  // runs of one method share an x-scale, so a shorter line is a run that has not got as far; Compare has one for all
  const shown = r => !cmp || (live(r) && !S.off.has(r.name) && r.kind === S.kind);
  const xmax = variant => Math.max(1, ...runs.filter(r => shown(r) && (cmp || r.variant === variant)).map(r => r.step || 0));
  const section = kind => {
    const K = KINDS[kind], C = cmp && K.cols.find(c => c.k === S.metric[kind]), mine = runs.filter(r => r.kind === kind && shown(r));
    let h = `<div class="hd" style="grid-row:1;grid-column:1/3"><span class="caps">${cmp ? '' : K.name}</span></div>`, row = 2;
    K.cols.forEach((c, i) => h += `<div class="hd" style="grid-row:1;grid-column:${i + 3}">${cmp && c !== C && !c.scalar ? `<a href="#compare/${c.k}"><span class="caps">${c.name}</span></a>` : `<span class="caps">${c === C ? c.full || c.name : c.name}</span>`}</div>`);
    for (const variant of [...new Set(mine.map(r => r.variant))]) {
      h += `<div class="gh" style="grid-row:${row++};grid-column:${cmp ? '1/3' : '1/-1'}"><span class="caps">${esc(variant)}</span></div>`;
      const items = [];
      for (const group of [...new Set(mine.filter(r => r.variant === variant).map(r => r.group))]) {
        const seeds = mine.filter(r => r.group === group), ready = seeds.filter(live);
        if ((cmp ? S.avg : S.fold) && ready.length > 1) items.push({ runs: ready, mean: true }, ...seeds.filter(r => !live(r)).map(r => ({ runs: [r] })));
        else items.push(...seeds.map(r => ({ runs: [r] })));
      }
      for (const it of items) {
        const idx = rows.push(it) - 1, r = it.runs[0];
        it.name = it.mean ? `${prefix(it.runs.map(r => r.name))}, mean of ${it.runs.length} seeds` : r.name;
        h += `<div class="chk" style="grid-row:${row};grid-column:1">${cmp ? `<i class="key" style="background:${color(r)}"></i>` : ''}</div>
          <div class="lab" style="grid-row:${row};grid-column:${cmp ? 2 : '1/3'}">${it.mean ? `<span class="name">${esc(prefix(it.runs.map(r => r.name)))}</span><div class="st">mean of ${it.runs.length} seeds, band is 1 sd</div>`
            : `<a class="name" href="#run/${encodeURIComponent(r.name)}">${esc(r.name)}</a><div class="st">${statusText(r)}</div>${progress(r)}`}</div>`;
        if (!live(r)) h += `<div class="emptyrow" style="grid-row:${row};grid-column:3/-1">No metrics yet</div>`;
        else K.cols.forEach((c, i) => { if (c !== C) h += `<div class="cell" data-i="${idx}" data-kind="${kind}" data-c="${i}" style="grid-row:${row};grid-column:${i + 3}"></div>`; });
        row++;
      }
    }
    if (cmp) h += `<div class="ov" style="grid-row:2/${row + 1};grid-column:${K.cols.indexOf(C) + 3}"></div>
      <div class="pick" style="grid-row:${row};grid-column:1/3">${folded ? `<label><input type="checkbox" id="avg" ${S.avg ? 'checked' : ''}>Average seeds</label>` : ''}
        <span class="caps">Runs</span>${runs.filter(r => r.kind === kind && live(r)).map(r => `<label><input type="checkbox" data-sel="${esc(r.name)}" ${S.off.has(r.name) ? '' : 'checked'}>${esc(r.name)}</label>`).join('')}</div>`;
    return `<div class="wall${cmp ? ' compact' : ''}" style="grid-template-columns:24px var(--label-w) ${K.cols.map(c => !cmp ? 'minmax(0,1fr)' : c === C ? 'minmax(0,4.6fr)' : 'minmax(0,.72fr)').join(' ')}">${h}</div>`;
  };
  el.innerHTML = `<div class="title"><h1>${cmp ? 'Compare' : 'Runs'}</h1>
      ${cmp && kinds.length > 1 ? `<div class="seg" role="group" aria-label="Kind of model">${kinds.map(k => `<button data-kind="${k}" aria-pressed="${k === S.kind}">${KINDS[k].name}</button>`).join('')}</div>` : ''}
      ${!cmp && folded ? `<button class="textbtn" id="fold" aria-pressed="${S.fold}">${S.fold ? 'Show seeds' : 'Average seeds'}</button>` : ''}
      <span class="grow"></span><span class="hstep"><span class="caps">Step</span><span class="val num" id="stepv">latest</span></span></div>
    <div class="walls" tabindex="0" aria-label="Run matrix. Left and right arrow keys move one step cursor through every chart; Escape clears it.">${(cmp ? [S.kind] : kinds).map(section).join('')}</div>
    ${cmp ? `<div class="sec cols2"><div><span class="caps">Config differences</span><div id="diff"></div></div><div><span class="caps">Results</span><div id="res"></div></div></div>` : ''}`;

  const L = link($('.walls', el), x => $('#stepv', el).textContent = x == null ? 'latest' : int(x));
  L.xmax = Math.max(...rows.map(it => xmax(it.runs[0].variant)), 1);
  const line = (it, k) => it.mean ? meanBand(it.runs.map(r => xy(r, k))) : (([x, y]) => ({ x, y }))(xy(it.runs[0], k));
  // one y-scale per column within a kind, shared by every row so the eye can compare down it
  const scales = {}, scale = (kind, c) => scales[kind + c.k] ||= (() => {
    const ys = runs.filter(r => r.kind === kind).flatMap(r => xy(r, c.k)[1]), log = canLog(c, ys);
    return { log, dom: ys.length ? domain(ys, log) : [0, 1] };
  })();
  for (const cell of el.querySelectorAll('.cell')) {
    const it = rows[cell.dataset.i], kind = cell.dataset.kind, c = KINDS[kind].cols[cell.dataset.c];
    if (c.scalar) {
      const v = mean(it.runs.map(c.scalar).filter(v => v != null));
      cell.innerHTML = `<div class="ch-head"><span class="val${v == null ? ' miss' : ''}">${v == null ? 'none' : c.f(v)}</span></div>`;
      continue;
    }
    const s = line(it, c.k);
    chart(cell, { series: [s], ...scale(kind, c), xmax: xmax(it.runs[0].variant), h: 34, f: c.f, link: L, label: `${c.full || c.name} for ${it.name}, last value ${s.y.length ? c.f(last(s.y)) : 'none'}` });
  }
  if (cmp) {
    const C = KINDS[S.kind].cols.find(c => c.k === S.metric[S.kind]), series = rows.map(it => ({ name: it.name, color: color(it.runs[0]), ...line(it, C.k) }));
    if (rows.length) chart($('.ov', el), { series, log: canLog(C, series.flatMap(s => s.y)), xmax: L.xmax, h: Math.max(300, rows.length * 80), axes: true, f: C.f, link: L, label: `${C.full || C.name}, ${series.map(s => `${s.name} ${s.y.length ? C.f(last(s.y)) : 'none'}`).join(', ')}` });
    else $('.ov', el).innerHTML = '<p class="muted">No runs selected</p>';
    renderDiff($('#diff', el), rows);
    renderResults($('#res', el), results.filter(r => r.model === S.kind));
  }
  const again = () => keepFocus(() => renderWall(el, data, cmp));
  el.onclick = e => {
    if (e.target.id === 'fold') S.fold = !S.fold;
    else if (e.target.closest('.seg') && e.target.dataset.kind) S.kind = e.target.dataset.kind;
    else return;
    again();
  };
  el.onchange = e => {
    if (e.target.id === 'avg') S.avg = e.target.checked;
    else if (e.target.dataset.sel) S.off[e.target.checked ? 'delete' : 'add'](e.target.dataset.sel);
    again();
  };
}
// redraws with fn and puts the keyboard focus back on the control that had it
function keepFocus(fn) {
  const a = document.activeElement, sel = a?.dataset.sel ? `[data-sel="${CSS.escape(a.dataset.sel)}"]` : a?.dataset.kind ? `.seg [data-kind="${a.dataset.kind}"]` : a?.dataset.ep ? `[data-ep="${a.dataset.ep}"]` : a?.id ? '#' + a.id : a?.classList.contains('walls') ? '.walls' : null;
  fn(); if (sel) $(sel)?.focus();
}

// the config keys on which the compared groups of seeds differ, outside `run`
function renderDiff(host, rows) {
  const groups = [...new Map(rows.map(it => [it.runs[0].group, it])).values()], flat = groups.map(it => new Map(flatten(it.runs[0].config).filter(([k]) => !k.startsWith('run.')))), label = it => prefix(rows.filter(o => o.runs[0].group === it.runs[0].group).flatMap(o => o.runs.map(r => r.name)));
  const keys = [...new Set(flat.flatMap(f => [...f.keys()]))].filter(k => new Set(flat.map(f => f.get(k))).size > 1).sort();
  host.innerHTML = groups.length < 2 ? `<p class="muted">${groups.length ? 'The selected runs differ only by seed' : 'No runs selected'}</p>`
    : `<table><thead><tr><th>Key</th>${groups.map(it => `<th>${esc(label(it))}</th>`).join('')}</tr></thead><tbody>${keys.map(k => `<tr><td class="mono">${esc(k)}</td>${flat.map(f => `<td class="mono">${esc(f.get(k) ?? 'not set')}</td>`).join('')}</tr>`).join('')}</tbody></table>`;
}

// the headline rows of the results table, each with its 95% interval drawn on a scale shared by its metric
function renderResults(host, all) {
  const rows = all.filter(r => RESULTS[r.kind]?.[1] === r.metric).sort((a, b) => a.kind.localeCompare(b.kind) || b.mean - a.mean), W = 180;
  if (!rows.length) { host.innerHTML = '<p class="muted">No result files yet</p>'; return; }
  host.innerHTML = `<table><thead><tr><th>Run</th><th>Metric</th><th class="n">Seeds</th><th class="n">Mean</th><th class="n">95% interval</th><th></th></tr></thead><tbody>${rows.map(r => {
    const [name, , f] = RESULTS[r.kind], ci = r.half_width ?? 0, same = rows.filter(o => o.kind === r.kind), lo = Math.min(...same.map(o => o.mean - (o.half_width ?? 0))), hi = Math.max(...same.map(o => o.mean + (o.half_width ?? 0)));
    const pad = (hi - lo || Math.abs(hi) || 1) * .1, px = v => 6 + (v - lo + pad) / (hi - lo + 2 * pad) * (W - 12), range = r.n > 1 ? `${f(r.mean - ci)} to ${f(r.mean + ci)}` : 'one seed';
    return `<tr><td>${esc(r.name)}</td><td>${name}</td><td class="n">${r.n}</td><td class="n">${f(r.mean)}</td><td class="n">${range}</td>
      <td><svg width="${W}" height="14" role="img" aria-label="${f(r.mean)}, ${r.n > 1 ? '95% interval ' + range : 'one seed'}"><line class="ci-axis" x1="6" x2="${W - 6}" y1="7" y2="7"/><line class="ci" x1="${px(r.mean - ci)}" x2="${px(r.mean + ci)}" y1="7" y2="7"/><circle class="ci-dot" cx="${px(r.mean)}" cy="7" r="4"/></svg></td></tr>`;
  }).join('')}</tbody></table>`;
}

// the two clocks of Rollouts: every episode together, and the one that is open
const R = { timer: null, etimer: null };

// d: what the server holds of a run's planning evaluation. Returns a function that takes a longer d while it runs.
function renderRollouts(el, names, name, d) {
  const S = d.settings, n = S.episodes, cols = S.columns, budget = S.eval_budget, pad = v => String(v).padStart(2, '0');
  const images = new Map(), load = path => images.get(path) || images.set(path, new Promise(done => { const im = new Image(); im.onload = () => done(im); im.src = fileUrl(name, path); })).get(path);
  // every episode's frame at one step is a tile of one image
  const tile = (cv, im, i) => {
    const w = im.naturalWidth / cols, h = im.naturalHeight / Math.ceil(n / cols), c = cv.getContext('2d');
    c.imageSmoothingEnabled = w * 2 >= cv.width;
    c.drawImage(im, i % cols * w, Math.floor(i / cols) * h, w, h, 0, 0, cv.width, cv.height);
  };
  let eps, done, t = d.steps.length - 1, et = 0, ep = null, shown = -1, planned = -1;
  const derive = () => {
    done = d.steps.length > budget;
    eps = Array.from({ length: n }, (_, i) => { const at = d.steps.findIndex(s => s.success[i]); return { i, ok: at >= 0, len: at < 0 ? d.steps.length - 1 : at }; });
  };
  derive();
  el.innerHTML = `<div class="title"><h1>Rollouts</h1><div class="seg" role="group" aria-label="Model">${names.map(m => `<a href="#rollouts/${encodeURIComponent(m)}"${m === name ? ' aria-current="true"' : ''}>${esc(m)}</a>`).join('')}</div>
      <span class="grow"></span><p class="num note">${esc(S.planner)}, horizon ${S.horizon}, budget ${budget}</p><a class="act" href="#run/${encodeURIComponent(name)}">Training</a></div>
    <div class="tally"><div><span class="big num" id="rate"></span><span id="ratel"></span></div><div><span class="big num" id="mean"></span><span>mean steps to reach it</span></div></div>
    <div class="transport"><button class="play" id="play">Play all</button><input type="range" id="t" min="0" aria-label="Step, for every episode"><span class="num" id="tv"></span></div>
    <section class="focus" hidden>
      <h2><span id="eh"></span><span id="es"></span><span class="grow"></span><button class="textbtn" id="close">Close</button></h2>
      <figure><canvas id="big" width="576" height="576"></canvas></figure>
      <div><figure><canvas id="goal" width="288" height="288"></canvas><figcaption>Goal</figcaption></figure></div>
      <div class="etransport"><button class="play" id="eplay">Play</button><input type="range" id="et" min="0" aria-label="Step in this episode"><span class="num" id="etv"></span></div>
      <div class="fcharts"><div id="dist" tabindex="0" aria-label="Latent distance to goal. Arrow keys move a step cursor."></div><div id="cost" tabindex="0" aria-label="Planner cost. Arrow keys move an iteration cursor."></div></div>
    </section>
    <div id="grids"></div>`;
  const scrub = $('#t', el), escrub = $('#et', el), focus = $('.focus', el), dl = link($('#dist', el)), cl = link($('#cost', el), null, 'iteration');
  let tiles = [];
  const status = e => e.ok ? `success at step ${e.len}` : done ? `failed, budget of ${budget} steps used` : 'running';
  // while the evaluation runs the episodes stay in one grid, so that none moves when it succeeds
  const grids = () => {
    const group = (title, list) => `<div class="eph"><span class="caps">${title}</span><span class="muted num">${list.length}</span></div><div class="eps">${list.map(e => `<button class="ep" data-ep="${e.i}"><canvas width="208" height="208"></canvas><span class="cap"></span></button>`).join('')}</div>`;
    $('#grids', el).innerHTML = done ? group('Failed', eps.filter(e => !e.ok)) + group('Success', eps.filter(e => e.ok)) : group('Episodes', eps);
    tiles = [...el.querySelectorAll('.ep')];
  };
  const head = () => {
    const wins = eps.filter(e => e.ok);
    $('#rate', el).textContent = Math.round(wins.length / n * 100) + '%';
    $('#ratel', el).textContent = `of ${n} episodes reached the goal${done ? '' : ' so far'}`;
    $('#mean', el).textContent = wins.length ? (wins.reduce((a, e) => a + e.len, 0) / wins.length).toFixed(1) : 'none';
    scrub.max = d.steps.length - 1;
    for (const b of tiles) {
      const e = eps[b.dataset.ep];
      b.setAttribute('aria-label', `Episode ${e.i}, ${status(e)}`);
      $('.cap', b).innerHTML = `<b>${pad(e.i)}</b>${e.ok ? `${e.len} step${e.len === 1 ? '' : 's'}` : ''}`;
    }
  };
  const drawTiles = async () => {
    const at = t; scrub.value = at; $('#tv', el).textContent = `step ${pad(at)} of ${budget}`;
    const im = await load(d.steps[at].path);
    if (at === t) for (const b of tiles) tile($('canvas', b), im, +b.dataset.ep);
  };
  const drawEp = async () => {
    focus.hidden = ep == null;
    for (const b of tiles) b.setAttribute('aria-pressed', b.dataset.ep == ep);
    if (ep == null) return;
    const e = eps[ep], dist = d.steps.map(s => s.distance[ep]), k = et = Math.min(et, e.len), key = `${ep} ${d.steps.length}`;
    if (shown !== key) {
      shown = key; planned = -1; escrub.max = e.len;
      $('#eh', el).textContent = `Episode ${pad(e.i)}`; $('#es', el).textContent = status(e);
      load(d.goal).then(im => ep === e.i && tile($('#goal', el), im, e.i));
      dl.charts = []; dl.xmax = budget;
      chart($('#dist', el), { title: 'Latent distance to goal', series: [{ x: dist.map((_, i) => i), y: dist }], xmax: budget, h: 120, axes: true, f: fmt, link: dl, label: `Latent distance to goal over ${dist.length - 1} steps, ending at ${fmt(last(dist))}` });
    }
    escrub.value = k; $('#etv', el).textContent = `step ${pad(k)} of ${e.len}`;
    dl.rest = k / budget; dl.set(dl.x);
    const plan = d.steps.findLastIndex((s, i) => i <= k && s.cost);
    if (plan !== planned) {
      planned = plan; cl.charts = [];
      const y = plan < 0 ? [] : d.steps[plan].cost[ep];
      cl.xmax = Math.max(1, y.length);
      chart($('#cost', el), { title: `Planner cost, plan made at step ${Math.max(0, plan)}`, series: [{ x: y.map((_, i) => i + 1), y }], xmax: cl.xmax, h: 90, axes: true, f: fmt, link: cl, label: `Planner cost over ${y.length} iterations for the plan made at step ${Math.max(0, plan)}` });
    }
    const im = await load(d.steps[k].path);
    if (ep === e.i && k === et) tile($('#big', el), im, e.i);
  };
  const clock = (btn, label, key, max, get, set) => {
    const stop = () => { clearInterval(R[key]); R[key] = null; btn.textContent = label; };
    btn.onclick = () => {
      if (R[key]) return stop();
      if (get() >= max()) set(0);
      btn.textContent = 'Pause';
      R[key] = setInterval(() => { set(get() + 1); if (get() >= max()) stop(); }, 140);
    };
    return stop;
  };
  const stopAll = clock($('#play', el), 'Play all', 'timer', () => d.steps.length - 1, () => t, v => { t = v; drawTiles(); });
  const stopEp = clock($('#eplay', el), 'Play', 'etimer', () => eps[ep].len, () => et, v => { et = v; drawEp(); });
  scrub.oninput = () => { stopAll(); t = +scrub.value; drawTiles(); };
  escrub.oninput = () => { stopEp(); et = +escrub.value; drawEp(); };
  el.onclick = e => {
    const b = e.target.closest('.ep');
    if (e.target.id === 'close') { stopEp(); const open = tiles.find(b => b.dataset.ep == ep); ep = null; drawEp(); open?.focus(); }
    else if (b) { stopEp(); ep = +b.dataset.ep; et = 0; drawEp(); focus.scrollIntoView({ behavior: matchMedia('(prefers-reduced-motion: reduce)').matches ? 'auto' : 'smooth', block: 'start' }); }
  };
  el.onchange = null;
  grids(); head(); drawTiles();
  return next => {
    // a wall left on the latest step follows the evaluation
    const follow = t === d.steps.length - 1 && !R.timer, was = done;
    d = next; derive();
    if (done !== was) keepFocus(grids);
    head();
    if (follow) t = d.steps.length - 1;
    drawTiles(); drawEp();
  };
}

function renderRun(el, r) {
  const cfg = r.config, meta = r.meta, reg = cfg.loss?.regularizer;
  const facts = [['Method', [r.variant, reg].filter(Boolean).join(', ')], ['Dataset', cfg.data?.dataset ?? cfg.data?.path?.split('/').pop()], ['Seed', r.seed], ['Device', meta.device_name ?? meta.device],
    ['Commit', meta.git_commit && meta.git_commit.slice(0, 7) + (meta.git_dirty ? ', with local changes' : '')], ['Started', meta.time?.slice(0, 16).replace('T', ' ')],
    ['Steps per second', r.steps_per_second && fmt(r.steps_per_second)],
    ...Object.entries(RESULTS).filter(([kind, [, m]]) => typeof r.results[kind]?.[m] === 'number').map(([kind, [label, m, f]]) => [label, f(r.results[kind][m])])];
  el.innerHTML = `<a class="back" href="#runs">All runs</a>
    <div class="runhead"><div><h1>${esc(r.name)}</h1><p id="status"></p>${r.rollouts ? `<a class="act" href="#rollouts/${encodeURIComponent(r.name)}">Rollouts</a>` : ''}</div><div><div class="big num" id="step"></div><div class="of" id="of"></div></div></div>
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
      chart(host, { title: c.title, series: [{ x, y }], log: canLog(c, y), xmax: L.xmax, h: 150, axes: true, f, link: L, label: `${c.title}, ${x.length} points, last ${f(last(y))}` });
    }
  };
  draw();
  let shown = '';
  const media = list => {
    const key = JSON.stringify(list); if (key === shown) return; shown = key;
    const src = m => fileUrl(r.name, m.path);
    $('#media', el).hidden = !list.length;
    $('#media .media', el).innerHTML = list.map(m => `<figure><figcaption><span class="caps">${esc(m.kind.replaceAll('_', ' '))}</span><span class="num">${int(m.step)}</span></figcaption>${m.path.endsWith('.mp4') ? `<video src="${src(m)}" controls loop muted playsinline></video>` : `<img src="${src(m)}" alt="${esc(m.caption || m.kind)}">`}</figure>`).join('');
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
  // no age is sent, so the page's own stands until the status changes
  es.addEventListener('status', e => { const s = JSON.parse(e.data); if (s.status !== r.status) r.age = 0; Object.assign(r, s); head(); });
  es.addEventListener('media', e => media(JSON.parse(e.data)));
  es.addEventListener('reset', () => { es.close(); route(); });
  return () => es.close();
}

let leave = null;
async function route() {
  leave?.(); leave = null;
  const [page, arg] = (location.hash.slice(1) || 'runs').split('/'), el = $('#main'), here = location.hash;
  for (const a of document.querySelectorAll('nav a')) a.toggleAttribute('aria-current', a.hash === (['compare', 'rollouts'].includes(page) ? '#' + page : '#runs'));
  const get = async url => { const res = await fetch(url); return res.ok ? res.text() : null; };
  if (page === 'run' && arg) {
    const name = decodeURIComponent(arg), text = await get(`/api/runs/${encodeURIComponent(name)}`);
    if (location.hash !== here) return;
    document.title = `${name}, jepa-playground`;
    if (text) leave = renderRun(el, JSON.parse(text));
    else el.innerHTML = `<a class="back" href="#runs">All runs</a><p class="muted">No run named ${esc(name)}</p>`;
    return;
  }
  if (page === 'rollouts') {
    const list = JSON.parse(await get('/api/runs') || '{"runs":[]}'), names = list.runs.filter(r => r.rollouts).map(r => r.name), name = arg ? decodeURIComponent(arg) : names[0];
    const fetchRollouts = async () => JSON.parse(await get(`/api/runs/${encodeURIComponent(name)}/rollouts`).catch(() => null) || 'null');
    let d = name && await fetchRollouts();
    if (location.hash !== here) return;
    document.title = 'Rollouts, jepa-playground';
    if (!d?.steps.length) { el.innerHTML = `<div class="title"><h1>Rollouts</h1></div><p class="muted">${name ? `No planning evaluation in ${esc(name)}` : `No planning evaluations in ${esc(list.root ?? 'the runs directory')}`}</p>`;
      // one may start at any time
      const retry = setTimeout(route, 2000); leave = () => clearTimeout(retry);
      return;
    }
    const update = renderRollouts(el, names, name, d);
    const timer = setInterval(async () => {
      const next = await fetchRollouts();
      if (location.hash !== here || !next) return;
      // a shorter list is a new evaluation, which starts the screen again
      if (next.steps.length < d.steps.length || next.goal !== d.goal) route();
      else if (next.steps.length > d.steps.length) update(d = next);
    }, 2000);
    leave = () => { clearInterval(timer); clearInterval(R.timer); clearInterval(R.etimer); R.timer = R.etimer = null; };
    return;
  }
  const cmp = page === 'compare', col = cmp && KINDS[S.kind].cols.find(c => c.k === arg && !c.scalar);
  if (col) S.metric[S.kind] = arg;
  document.title = `${cmp ? 'Compare' : 'Runs'}, jepa-playground`;
  let shown = null;
  const load = async () => {
    const [text, results] = await Promise.all([get('/api/runs'), cmp ? get('/api/results') : '[]']).catch(() => []);
    if (location.hash !== here || !text || !results) return;
    // ages tick on every load, so compare what is drawn apart from them
    const data = { ...JSON.parse(text), results: JSON.parse(results) }, key = JSON.stringify([data.results, data.runs.map(r => ({ ...r, age: statusText(r) }))]);
    if (key === shown) return;
    shown = key;
    keepFocus(() => renderWall(el, data, cmp));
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
