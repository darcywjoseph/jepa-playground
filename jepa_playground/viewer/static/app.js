const $ = (s, el = document) => el.querySelector(s);
const last = a => a[a.length - 1];
const fmt = v => { const a = Math.abs(v); if (!a) return '0'; if (a >= 1e4) return Math.round(v).toLocaleString('en'); if (a >= 100) return v.toFixed(0); if (a >= 10) return v.toFixed(1); if (a >= .01) return String(+v.toPrecision(3)); return v.toExponential(1); };
const pct = v => (v * 100).toFixed(1) + '%';
const r2f = v => v.toFixed(2);
const int = v => Math.round(v).toLocaleString('en');
const esc = s => String(s).replace(/[&<>"]/g, c => ({ '&': '&amp;', '<': '&lt;', '>': '&gt;', '"': '&quot;' })[c]);
const nearest = (xs, x) => { let lo = 0, hi = xs.length - 1; while (hi - lo > 1) { const mid = lo + hi >> 1; xs[mid] < x ? lo = mid : hi = mid; } return x - xs[lo] <= xs[hi] - x ? lo : hi; };
const ago = s => s < 5 ? 'a moment' : s < 90 ? `${Math.round(s)} s` : s < 5400 ? `${Math.round(s / 60)} min` : s < 129600 ? `${Math.round(s / 3600)} h` : `${Math.round(s / 86400)} d`;
const statusText = r => ({ finished: `finished ${ago(r.age)} ago`, running: 'running', stale: `stale for ${ago(r.age)}` })[r.status];
const fileUrl = (name, path) => `/api/runs/${encodeURIComponent(name)}/file/${path.split('/').map(encodeURIComponent).join('/')}`;
const xy = (run, k) => run.series[k] || [[], []];
const flatten = (o, prefix = '') => Object.entries(o).flatMap(([k, v]) => v && typeof v === 'object' && !Array.isArray(v) ? flatten(v, prefix + k + '.') : [[prefix + k, JSON.stringify(v)]]);

const curve = { loss: { k: 'loss', name: 'Loss', log: true, f: fmt }, feature_std: { k: 'feature_std', name: 'Feature std', full: 'Feature standard deviation [held-out batch]', f: fmt }, rankme: { k: 'rankme', name: 'RankMe', full: 'RankMe [held-out batch]', f: fmt } };
const KINDS = {
  image: { name: 'Representation models', cols: [curve.loss, { k: 'probe_acc', name: 'Online probe [train]', full: 'Online probe accuracy [training batch]', f: pct }, { k: 'knn_acc', name: 'kNN accuracy', f: pct }, curve.feature_std, curve.rankme] },
  world: { name: 'Action-conditioned models', cols: [curve.loss, { k: 'prediction_loss', name: 'Prediction loss', log: true, f: fmt }, curve.feature_std, curve.rankme,
    { k: 'state_r2', name: 'State probe R²', f: v => v.toFixed(3), scalar: r => r.results.state_probe?.r2 }, { k: 'plan', name: 'Planning success', f: v => Math.round(v * 100) + '%', scalar: r => r.results.plan?.success_rate }] },
};
const SHEET = [
  { k: 'loss', title: 'Loss', log: true }, { k: 'probe_acc', title: 'Online probe accuracy [training batch]', f: pct }, { k: 'knn_acc', title: 'kNN accuracy', f: pct },
  { k: 'feature_std', title: 'Feature std, mean' }, { k: 'feature_std_min', title: 'Feature std, min' }, { k: 'rankme', title: 'RankMe, pooled features' }, { k: 'token_rankme', title: 'RankMe, tokens' },
  ...[['context_encoder_', 'trained encoder'], ['prediction_', 'predictions']].flatMap(([p, of]) => [{ k: p + 'feature_std', title: `Feature std, mean, ${of}` }, { k: p + 'feature_std_min', title: `Feature std, min, ${of}` }, { k: p + 'rankme', title: `RankMe, pooled features, ${of}` }, { k: p + 'token_rankme', title: `RankMe, tokens, ${of}` }]),
  { k: 'prediction_loss', title: 'Prediction loss', log: true }, { k: 'mean_target_loss', title: 'Loss of predicting the mean target', log: true }, { k: 'true_action_loss', title: 'Loss with the true actions [held-out batch]', log: true }, { k: 'shuffled_action_loss', title: 'Loss with shuffled actions [held-out batch]', log: true }, ...[['', 'Rollout error'], ['copy_', 'Error of predicting no change']].flatMap(([p, of]) => Array.from({ length: 15 }, (_, i) => i + 1).map(h => ({ k: `rollout_${p}mse_h${h}`, title: `${of} after ${h} action${h > 1 ? 's' : ''} [held-out batch]`, log: true }))), { k: 'regularizer_loss', title: 'Regulariser loss', log: true }, { k: 'probe_loss', title: 'Online probe loss', log: true },
  { k: 'target_norm', title: 'Target norm' }, { k: 'target_encoder_distance', title: 'Target encoder distance, relative' },
  ...['encoder', 'linear_head', 'projector', 'predictor'].map(p => ({ k: p + '_grad_norm', title: `Gradient norm, ${p.replace('_', ' ')}`, log: true })),
  { k: 'lr', title: 'Learning rate', f: v => v.toExponential(1) }, { k: 'wd', title: 'Weight decay' },
];
// the planners other than the default that the run has a planning result for.
const planners = r => Object.keys(r.results).filter(k => k.startsWith('plan-') && typeof r.results[k].success_rate === 'number').map(k => k.slice(5)).sort();
const PLAN_ROWS = [['planning success', 'success_rate', 'Episodes that reached the goal by planning. One that starts at it has to be there still after its first step.'], ['started at the goal', 'solved_at_start', 'Episodes that were at the goal before the first action.'], ['planning success on the rest', 'success_rate_unsolved', 'Success among the episodes that did not start at the goal.']];
// [name, run => value, what it measures] for the default planner and each other one the runs have a result for. The last two rows of a planner are left out when no run has them.
const planRows = runs => [...new Set(['', ...runs.flatMap(planners)])].sort().flatMap(p => PLAN_ROWS.map(([name, m, why]) => [name + (p && ` [${p} planner]`), r => r.results['plan' + (p && '-' + p)]?.[m], why])).filter(([name, get]) => name === 'planning success' || runs.some(r => get(r) != null));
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
const canLog = (c, ys) => !!c.log && ys.every(v => v > 0);
function domain(ys, log) {
  // means of the same value can differ in their last digit, a range too small to put ticks in.
  const lo = Math.min(...ys), hi = Math.max(...ys), pad = (hi - lo > Math.abs(hi) * 1e-9 ? hi - lo : Math.abs(hi) || 1) * .05;
  return log ? [lo / 1.08, hi * 1.08] : [lo - pad, hi + pad];
}

const reach = (xs, x) => x == null ? xs.length - 1 : x > last(xs) + (xs.length > 1 ? xs[1] - xs[0] : 0) / 2 ? -1 : nearest(xs, x);
const union = xs => [...new Set(xs.flat())].sort((a, b) => a - b);
function meanBand(lines) {
  const x = lines.reduce((a, l) => (last(l[0]) ?? -1) > (last(a) ?? -1) ? l[0] : a, []), y = [], lo = [], hi = [];
  for (const step of x) {
    const v = lines.map(l => l[1][l[0].length ? reach(l[0], step) : -1]).filter(n => n != null), mu = v.reduce((a, n) => a + n, 0) / v.length;
    const sd = v.length > 1 ? Math.sqrt(v.reduce((a, n) => a + (n - mu) ** 2, 0) / (v.length - 1)) : 0;
    y.push(mu); lo.push(mu - sd); hi.push(mu + sd);
  }
  return { x, y, lo, hi };
}

// with o.points, each point is marked and the cursor reads the values of the nearest step that has any.
function chart(host, o) {
  const series = o.series.filter(s => s.x.length), steps = o.points && union(series.map(s => s.x)), has = series.length > 0, multi = o.tip || o.series.length > 1;
  const [d0, d1] = o.dom || (has ? domain(series.flatMap(s => [...s.y, ...s.lo || [], ...s.hi || []]).filter(v => !o.log || v > 0), o.log) : [0, 1]);
  const F = o.log ? v => Math.log10(Math.max(v, d0)) : v => v;
  const X = v => v / o.xmax * 1000, Y = v => 96 - (F(v) - F(d0)) / (F(d1) - F(d0) || 1) * 92;
  const path = (x, y) => x.map((v, i) => (i ? 'L' : 'M') + X(v).toFixed(1) + ',' + Y(y[i]).toFixed(2)).join('');
  const yt = o.axes && has ? (o.log ? logTicks(d0, d1) : ticks(d0, d1)) : [], xt = o.axes ? ticks(0, o.xmax, 4) : [];
  const xl = v => o.xmax >= 1e4 && v ? +(v / 1e3).toPrecision(3) + 'k' : String(v);
  host.classList.add('chart'); host.classList.toggle('axes', !!o.axes); host.classList.toggle('points', !!o.points);
  host.innerHTML = `<div class="ch-head">${o.title ? `<span class="caps">${esc(o.title)}</span>` : ''}<span class="val"></span></div>
    <div class="plot" data-xmax="${o.xmax}" style="height:${o.h}px" role="img" aria-label="${esc(o.label)}">
      ${yt.map(v => `<span class="yt num">${o.points && o.f === pct ? +(v * 100).toFixed(1) + '%' : tickFmt(v, o.f)}</span>`).join('')}
      <svg viewBox="0 0 1000 100" preserveAspectRatio="none" aria-hidden="true">
        ${yt.map(v => `<line class="gl" x1="0" x2="1000" y1="${Y(v)}" y2="${Y(v)}"/>`).join('')}
        ${o.axes ? `<line class="gl base" x1="0" x2="1000" y1="100" y2="100"/>` : ''}
        ${series.map(s => s.lo ? `<path class="band" style="fill:${s.color || 'var(--spark)'}" d="${path(s.x, s.hi)}L${path(s.x.toReversed(), s.lo.toReversed()).slice(1)}Z"/>` : '').join('')}
        ${series.map(s => `<path class="ln"${s.color ? ` style="stroke:${s.color}"` : ''} d="${path(s.x, s.y)}"/>`).join('')}
        ${o.points ? series.map(s => `<path class="ln pt"${s.color ? ` style="stroke:${s.color}"` : ''} d="${s.x.map((v, i) => `M${X(v).toFixed(1)},${Y(s.y[i]).toFixed(2)}h0`).join('')}"/>`).join('') : ''}
      </svg>
      <i class="xh" hidden></i>${series.map(s => `<i class="dot" hidden${s.color ? ` style="background:${s.color}"` : ''}></i>`).join('')}
      ${multi ? '<div class="tip" hidden></div>' : ''}
    </div>
    ${o.axes ? `<div class="xt">${xt.map(v => `<span class="num" style="left:${X(v) / 10}%">${xl(v)}</span>`).join('')}</div>` : ''}`;
  host.querySelectorAll('.yt').forEach((e, i) => e.style.top = Y(yt[i]) + '%');
  const val = $('.val', host), xh = $('.xh', host), dots = host.querySelectorAll('.dot'), tip = $('.tip', host);
  const set = at => {
    const x = at == null ? null : steps?.length ? steps[nearest(steps, at * o.xmax)] : at * o.xmax, at_ = series.map(s => steps && x != null ? s.x.indexOf(x) : reach(s.x, x));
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
      tip.innerHTML = series.map((s, n) => `<div><i class="key" style="background:${s.color}"></i><b>${at_[n] < 0 ? steps ? 'none' : 'not reached' : o.f(s.y[at_[n]])}</b><span>${esc(s.names?.[at_[n]] ?? s.name)}</span></div>`).join('');
      tip.style.left = at > .56 ? '' : `calc(${at * 100}% + 12px)`; tip.style.right = at > .56 ? `calc(${100 - at * 100}% + 12px)` : '';
    } else if (!has) { val.textContent = 'none'; val.classList.add('miss'); }
    else { val.classList.toggle('miss', at_[0] < 0); val.textContent = at_[0] < 0 ? 'not reached' : o.f(series[0].y[at_[0]]) + (steps ? ` at step ${int(series[0].x[at_[0]])}` : ''); }
  };
  o.link.charts.push(set); set(o.link.x ?? o.link.rest);
}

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

const get = async url => { const res = await fetch(url); return res.ok ? res.text() : null; };
const S = { refresh: null, kind: 'image', metric: { image: 'probe_acc', world: 'loss' }, avg: true, off: new Set(), fold: false };
const COLORS = 6;
const prefix = names => { let p = names[0]; for (const n of names) while (!n.startsWith(p)) p = p.slice(0, -1); return p.replace(/[_.-]+$/, '') || names[0]; };
const mean = v => v.length ? v.reduce((a, b) => a + b) / v.length : null;

function renderWall(el, data, cmp) {
  const { root, runs } = data, live = r => r.step != null;
  if (!runs.length) { el.innerHTML = `<div class="title"><h1>${cmp ? 'Compare' : 'Runs'}</h1></div><p class="muted">No runs in ${esc(root)}</p>`; return; }
  const kinds = Object.keys(KINDS).filter(k => runs.some(r => r.kind === k));
  if (cmp && !kinds.includes(S.kind)) S.kind = kinds[0];
  const color = r => { const i = [...new Set(runs.filter(o => o.kind === r.kind && live(o)).map(o => o.group))].indexOf(r.group); return i >= 0 && i < COLORS ? `var(--s${i + 1})` : 'var(--ink-3)'; };
  const folded = runs.some(r => live(r) && runs.some(o => o !== r && live(o) && o.group === r.group));
  const rows = [];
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
  const drawn = ['#snaps', '#res'].map(id => $(id, el));
  el.innerHTML = `<div class="title"><h1>${cmp ? 'Compare' : 'Runs'}</h1>
      ${cmp && kinds.length > 1 ? `<div class="seg" role="group" aria-label="Kind of model">${kinds.map(k => `<button data-kind="${k}" aria-pressed="${k === S.kind}">${KINDS[k].name}</button>`).join('')}</div>` : ''}
      ${!cmp && folded ? `<button class="textbtn" id="fold" aria-pressed="${S.fold}">${S.fold ? 'Show seeds' : 'Average seeds'}</button>` : ''}
      <span class="grow"></span><span class="hstep"><span class="caps">Step</span><span class="val num" id="stepv">latest</span></span></div>
    <div class="walls" tabindex="0" aria-label="Run matrix. Left and right arrow keys move one step cursor through every chart; Escape clears it.">${(cmp ? [S.kind] : kinds).map(section).join('')}</div>
    ${cmp ? `<div id="snaps"></div><div class="sec cols2"><div><span class="caps">Config differences</span><div id="diff"></div></div><div><span class="caps">Results</span><div id="res"></div></div></div>` : ''}`;

  const L = link($('.walls', el), x => $('#stepv', el).textContent = x == null ? 'latest' : int(x));
  L.xmax = Math.max(...rows.map(it => xmax(it.runs[0].variant)), 1);
  const line = (it, k) => it.mean ? meanBand(it.runs.map(r => xy(r, k))) : (([x, y]) => ({ x, y }))(xy(it.runs[0], k));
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
    // the charts and the table there were stay until the new ones are here, so that the page does not jump.
    for (const host of drawn) if (host?.shown) $('#' + host.id, el).replaceWith(host);
    S.refresh = () => {
      loadSnapshots($('#snaps', el), rows, color);
      // a run without metrics, such as an imported one, has no tick and is always in the table.
      loadResults($('#res', el), runs.filter(r => r.kind === S.kind && !S.off.has(r.name)).map(r => r.name));
    };
    S.refresh();
    renderDiff($('#diff', el), rows);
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
function keepFocus(fn) {
  const a = document.activeElement, sel = a?.dataset.sel ? `[data-sel="${CSS.escape(a.dataset.sel)}"]` : a?.dataset.kind ? `.seg [data-kind="${a.dataset.kind}"]` : a?.dataset.ep ? `[data-ep="${a.dataset.ep}"]` : a?.id ? '#' + a.id : a?.classList.contains('walls') ? '.walls' : a?.closest('#snaps') ? '#snaps .sheet' : null;
  fn(); if (sel) $(sel)?.focus();
}

function renderDiff(host, rows) {
  const groups = [...new Map(rows.map(it => [it.runs[0].group, it])).values()], flat = groups.map(it => new Map(flatten(it.runs[0].config).filter(([k]) => !k.startsWith('run.')))), label = it => prefix(rows.filter(o => o.runs[0].group === it.runs[0].group).flatMap(o => o.runs.map(r => r.name)));
  const keys = [...new Set(flat.flatMap(f => [...f.keys()]))].filter(k => new Set(flat.map(f => f.get(k))).size > 1).sort();
  host.innerHTML = groups.length < 2 ? `<p class="muted">${groups.length ? 'The selected runs differ only by seed' : 'No runs selected'}</p>`
    : `<table><thead><tr><th>Key</th>${groups.map(it => `<th>${esc(label(it))}</th>`).join('')}</tr></thead><tbody>${keys.map(k => `<tr><td class="mono">${esc(k)}</td>${flat.map(f => `<td class="mono">${esc(f.get(k) ?? 'not set')}</td>`).join('')}</tr>`).join('')}</tbody></table>`;
}

// a result's [label, metric, format]: for a planner other than the default, those of planning with the planner named.
const shown = r => RESULTS[r.kind] ?? (r.kind.startsWith('plan-') ? [`${RESULTS.plan[0]} [${esc(r.kind.slice(5))} planner]`, ...RESULTS.plan.slice(1)] : null);

function renderResults(host, all) {
  const rows = all.filter(r => shown(r)?.[1] === r.metric && r.mean !== null).sort((a, b) => a.kind.localeCompare(b.kind) || b.mean - a.mean), W = 180;
  if (!rows.length) { host.innerHTML = '<p class="muted">No probe or planning results for the selected runs</p>'; return; }
  host.innerHTML = `<table><thead><tr><th>Run</th><th>Metric</th><th class="n">Seeds</th><th class="n">Mean</th><th class="n">95% interval</th><th></th></tr></thead><tbody>${rows.map(r => {
    const [name, , f] = shown(r), same = rows.filter(o => o.kind === r.kind), lo = Math.min(...same.map(o => o.low ?? o.mean)), hi = Math.max(...same.map(o => o.high ?? o.mean));
    const pad = (hi - lo || Math.abs(hi) || 1) * .1, px = v => 6 + (v - lo + pad) / (hi - lo + 2 * pad) * (W - 12), range = r.low === null ? 'one seed' : `${f(r.low)} to ${f(r.high)}${r.episodes ? `, one seed, ${r.episodes} episodes` : ''}`;
    return `<tr><td>${esc(r.name)}</td><td>${name}</td><td class="n">${r.n}</td><td class="n">${f(r.mean)}</td><td class="n">${range}</td>
      <td><svg width="${W}" height="14" role="img" aria-label="${f(r.mean)}, ${r.low === null ? '' : '95% interval '}${range}"><line class="ci-axis" x1="6" x2="${W - 6}" y1="7" y2="7"/><line class="ci" x1="${px(r.low ?? r.mean)}" x2="${px(r.high ?? r.mean)}" y1="7" y2="7"/><circle class="ci-dot" cx="${px(r.mean)}" cy="7" r="4"/></svg></td></tr>`;
  }).join('')}</tbody></table>`;
}

// draws the table of the runs' results, if it changed. The server averages the seeds.
async function loadResults(host, names) {
  const url = host.asked = '/api/results?' + new URLSearchParams(names.map(name => ['run', name]));
  // keep the table through a failed request, unless it is of other runs.
  const text = await get(url).catch(() => null) ?? (host.drawn === url ? host.shown : null);
  if (host.asked !== url) return;
  host.drawn = url;
  if (text === host.shown) return;
  host.shown = text;
  if (text) renderResults(host, JSON.parse(text));
  else host.innerHTML = '<p class="muted">Could not load the results</p>';
}

// draws the snapshots of the rows of Compare, if they changed. The server averages the seeds of a row, as it does for `results`.
async function loadSnapshots(host, rows, color) {
  const urls = rows.map(it => '/api/snapshots?' + new URLSearchParams(it.runs.map(r => ['run', r.name]))), asked = host.asked = urls.join();
  const found = await Promise.all(urls.map(get)).catch(() => [null]);
  if (found.includes(null) || host.asked !== asked) return;
  const key = JSON.stringify([found, rows.map(it => [it.name, color(it.runs[0])])]);
  if (key === host.shown) return;
  host.shown = key;
  keepFocus(() => renderSnapshots(host, rows.map((it, i) => ({ ...it, curves: JSON.parse(found[i]) })), color));
}

// a chart for each metric of the rows' snapshots, and for each phase, since steps restart in each. Results of other evaluation settings are lines of their own.
function renderSnapshots(host, rows, color) {
  const charts = new Map();
  for (const it of rows) for (const c of it.curves) {
    const known = shown(c)?.[1] === c.metric ? shown(c) : null, key = JSON.stringify([c.kind, c.metric, c.phase]);
    if (!charts.has(key)) charts.set(key, { title: (known?.[0] ?? words(`${c.kind} ${c.metric}`)) + (c.phase ? `, ${c.phase}` : ''), f: known?.[2] ?? fmt, lines: [] });
    charts.get(key).lines.push({ it, c });
  }
  host.innerHTML = '';
  if (!charts.size) return;
  host.innerHTML = `<div class="sec"><span class="caps">Snapshots</span><div class="sheet${color ? ' wide' : ''}" tabindex="0" aria-label="Results of snapshots by training step. Arrow keys move one step cursor through every chart."></div></div>`;
  const sheet = $('.sheet', host), L = link(sheet);
  L.xmax = Math.max(...[...charts.values()].flatMap(({ lines }) => lines.flatMap(({ c }) => c.steps)));
  for (const { title, f, lines } of charts.values()) {
    const differ = Object.keys(Object.assign({}, ...lines.map(({ c }) => c.data))).filter(k => new Set(lines.map(({ c }) => JSON.stringify(c.data[k]))).size > 1);
    const series = lines.map(({ it, c }) => {
      const settings = differ.map(k => `, ${k} ${JSON.stringify(c.data[k]) ?? 'not set'}`).join(''), band = it.mean && { lo: c.values.map((v, i) => v - (c.std[i] ?? 0)), hi: c.values.map((v, i) => v + (c.std[i] ?? 0)) };
      return { x: c.steps, y: c.values, ...band, name: it.name + settings, names: it.mean && c.n.map(n => `${prefix(it.runs.map(r => r.name))}, mean of ${n < it.runs.length ? `${n} of ` : ''}${it.runs.length} seeds${settings}`), color: color?.(it.runs[0]) };
    });
    chart(sheet.appendChild(document.createElement('div')), { title, series, points: true, tip: !!color, xmax: L.xmax, h: color ? 220 : 150, axes: true, f, link: L, label: `${title}, ${series.map(s => `${s.names ? last(s.names) : s.name} ${f(last(s.y))} at step ${int(last(s.x))}`).join(', ')}` });
  }
}

const R = { timer: null, etimer: null };

function renderRollouts(el, names, name, d) {
  const S = d.settings, n = S.episodes, solved = (S.solved ?? []).filter(Boolean).length, cols = S.columns, budget = S.eval_budget, pad = v => String(v).padStart(2, '0');
  const images = new Map(), load = path => images.get(path) || images.set(path, new Promise(done => { const im = new Image(); im.onload = () => done(im); im.src = fileUrl(name, path); })).get(path);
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
  const grids = () => {
    const group = (title, list) => `<div class="eph"><span class="caps">${title}</span><span class="muted num">${list.length}</span></div><div class="eps">${list.map(e => `<button class="ep" data-ep="${e.i}"><canvas width="208" height="208"></canvas><span class="cap"></span></button>`).join('')}</div>`;
    $('#grids', el).innerHTML = done ? group('Failed', eps.filter(e => !e.ok)) + group('Success', eps.filter(e => e.ok)) : group('Episodes', eps);
    tiles = [...el.querySelectorAll('.ep')];
  };
  const head = () => {
    const wins = eps.filter(e => e.ok);
    $('#rate', el).textContent = Math.round(wins.length / n * 100) + '%';
    $('#ratel', el).textContent = `of ${n} episodes reached the goal${done ? '' : ' so far'}${solved ? ` [${solved} started at the goal]` : ''}`;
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
    const plan = d.steps.findLastIndex((s, i) => i <= k && s.cost?.[ep].length);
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
    ...planRows([r]).map(([name, get]) => [name[0].toUpperCase() + name.slice(1), get(r) == null ? null : pct(get(r))]),
    ...Object.entries(RESULTS).filter(([kind, [, m]]) => kind !== 'plan' && typeof r.results[kind]?.[m] === 'number').map(([kind, [label, m, f]]) => [label, f(r.results[kind][m])])];
  el.innerHTML = `<a class="back" href="#runs">All runs</a>
    <div class="runhead"><div><h1>${esc(r.name)}</h1><p id="status"></p>${r.rollouts ? `<a class="act" href="#rollouts/${encodeURIComponent(r.name)}">Rollouts</a>` : ''}</div><div><div class="big num" id="step"></div><div class="of" id="of"></div></div></div>
    <div class="sheet" tabindex="0" aria-label="Charts for ${esc(r.name)}. Arrow keys move one step cursor through every chart." id="sheet"></div>
    <div id="snaps"></div>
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
    const list = [...SHEET.filter(c => keys.includes(c.k)), ...keys.filter(k => !SHEET.some(c => c.k === k)).sort((a, b) => a.localeCompare(b, 'en', { numeric: true })).map(k => ({ k, title: k }))];
    L.charts = []; L.xmax = Math.max(1, r.step || 0);
    if (!list.length) { sheet.innerHTML = '<p class="muted">No metrics yet</p>'; return; }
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
    $('#media .media', el).innerHTML = list.map(m => `<figure><figcaption><span class="caps">${esc(m.kind.replaceAll('_', ' '))}</span><span class="num">${int(m.step)}</span></figcaption><img src="${src(m)}" alt="${esc(m.kind)}"></figure>`).join('');
  };
  media(r.media);
  let curves = '[]';
  const snapshots = list => {
    const key = JSON.stringify(list); if (key === curves) return; curves = key;
    keepFocus(() => renderSnapshots($('#snaps', el), [{ name: r.name, runs: [r], curves: list }]));
  };
  snapshots(r.snapshots);

  const es = new EventSource(`/api/runs/${encodeURIComponent(r.name)}/stream?offset=${r.offset}`);
  es.onmessage = e => {
    for (const { step, ...rest } of JSON.parse(e.data)) {
      r.step = Math.max(r.step ?? 0, step);
      for (const [k, v] of Object.entries(rest)) { const s = r.series[k] ||= [[], []]; s[0].push(step); s[1].push(v); }
    }
    for (const s of Object.values(r.series)) if (s[0].length > 4000) { const n = s[0].length - 1, keep = (_, i) => i % 2 === n % 2; s[0] = s[0].filter(keep); s[1] = s[1].filter(keep); }
    draw();
  };
  es.addEventListener('status', e => { const s = JSON.parse(e.data); if (s.status !== r.status) r.age = 0; Object.assign(r, s); head(); });
  es.addEventListener('media', e => media(JSON.parse(e.data)));
  es.addEventListener('snapshots', e => snapshots(JSON.parse(e.data)));
  es.addEventListener('reset', () => { es.close(); route(); });
  return () => es.close();
}

const A = { compare: [], slots: {}, axes: [], mode: 'state', paths: true, rot: { yaw: -0.6, pitch: 0.35 }, hover: null, held: false, stop: null };
const SERIES = ['--s2', '--s3', '--s4', '--s5', '--s6'];
const cssVar = n => getComputedStyle(document.documentElement).getPropertyValue(n).trim();
const words = n => n.replaceAll('_', ' ');
const method = r => [r.variant, r.config.loss?.regularizer].filter(Boolean).join(', ');
const analyses = new Map();

// Jacobi eigendecomposition of a symmetric 3x3 matrix. Eigenvectors are the columns.
function eig3(S) {
  const a = S.map(r => [...r]), V = [[1, 0, 0], [0, 1, 0], [0, 0, 1]];
  for (let sweep = 0; sweep < 20; sweep++) for (const [p, q] of [[0, 1], [0, 2], [1, 2]]) {
    if (Math.abs(a[p][q]) < 1e-15) continue;
    const tau = (a[q][q] - a[p][p]) / (2 * a[p][q]), t = (tau >= 0 ? 1 : -1) / (Math.abs(tau) + Math.sqrt(tau * tau + 1)), c = 1 / Math.sqrt(t * t + 1), s = t * c;
    const turn = (get, put) => { for (let k = 0; k < 3; k++) { const x = get(k, p), y = get(k, q); put(k, p, c * x - s * y); put(k, q, s * x + c * y); } };
    turn((k, j) => a[k][j], (k, j, v) => a[k][j] = v);
    turn((k, j) => a[j][k], (k, j, v) => a[j][k] = v);
    turn((k, j) => V[k][j], (k, j, v) => V[k][j] = v);
  }
  return [[a[0][0], a[1][1], a[2][2]], V];
}

// orthogonal Procrustes: the rotation R that minimises |B R - A|.
function rotation(A_, B) {
  const M = [0, 1, 2].map(i => [0, 1, 2].map(j => B.reduce((s, b, n) => s + b[i] * A_[n][j], 0)));
  const [vals, V] = eig3([0, 1, 2].map(i => [0, 1, 2].map(j => M.reduce((s, row) => s + row[i] * row[j], 0))));
  const v = [0, 1, 2].sort((x, y) => vals[y] - vals[x]).map(i => [V[0][i], V[1][i], V[2][i]]);
  const dot = (x, y) => x[0] * y[0] + x[1] * y[1] + x[2] * y[2], norm = x => Math.sqrt(dot(x, x)), u = [];
  const rest = w => u.reduce((w, e) => w.map((x, i) => x - dot(w, e) * e[i]), w);
  for (const k of [0, 1, 2]) {
    let w = rest(M.map(row => dot(row, v[k])));
    // fill a missing direction with any orthogonal unit vector.
    if (norm(w) < 1e-9) w = [[1, 0, 0], [0, 1, 0], [0, 0, 1]].map(rest).reduce((x, y) => norm(y) > norm(x) ? y : x);
    u.push(w.map(x => x / norm(w)));
  }
  return [0, 1, 2].map(i => [0, 1, 2].map(j => u.reduce((s, uk, k) => s + uk[i] * v[k][j], 0)));
}

// match each model's frames to the chosen model's and scale them to about [-1, 1].
function prepare(base, models) {
  const F = base.frames, K = base.names.length, n = F.episode.length;
  const lo = base.names.map((_, k) => Math.min(...F.state.map(s => s[k]))), hi = base.names.map((_, k) => Math.max(...F.state.map(s => s[k])));
  const unit = row => row.map((v, k) => hi[k] > lo[k] ? (v - lo[k]) / (hi[k] - lo[k]) * 2 - 1 : 0);
  const key = (f, i) => f.episode[i] + ':' + f.step[i];
  const scaled = rows => { const rms = Math.sqrt(rows.reduce((s, c) => s + c[0] ** 2 + c[1] ** 2 + c[2] ** 2, 0) / rows.length) || 1; return rows.map(c => c.map(x => x / rms * .9)); };
  const truth = { name: 'ground truth', truth: true, state: F.state.map(unit) };
  const ours = scaled(F.components);
  const out = models.map(m => {
    const at = new Map(m.data.frames.episode.map((_, j) => [key(m.data.frames, j), j])), rows = F.episode.map((_, i) => at.get(key(F, i)));
    const comps = scaled(m.data.frames.components), both = rows.flatMap((j, i) => j == null ? [] : [[ours[i], comps[j]]]);
    const R = m === models[0] || both.length < 3 ? [[1, 0, 0], [0, 1, 0], [0, 0, 1]] : rotation(both.map(p => p[0]), both.map(p => p[1]));
    const turn = c => [0, 1, 2].map(j => c[0] * R[0][j] + c[1] * R[1][j] + c[2] * R[2][j]);
    return { ...m, state: rows.map(j => j == null ? null : unit(m.data.frames.predicted[j])), pca: rows.map(j => j == null ? null : turn(comps[j])) };
  });
  const episodes = [...new Set(F.episode)], picked = [...new Set([0, episodes.length >> 1, episodes.length - 1])].map(i => episodes[i]);
  return { K, n, truth, models: out, paths: picked.map(e => F.episode.flatMap((x, i) => x === e ? [i] : [])) };
}

function renderAnalysis(el, data, chosen) {
  A.stop?.();
  el.onclick = el.onchange = null;
  const world = data.runs.filter(r => r.kind === 'world'), run = name => world.find(r => r.name === name), me = run(chosen.name);
  const env = me.analysis, same = world.filter(r => r.name !== me.name && (r.analysis === env || !r.analysis));
  A.compare = A.compare.filter(n => run(n)?.analysis === env && n !== me.name && analyses.has(n));
  const colour = name => {
    if (name === me.name) return cssVar('--s1');
    if (!(name in A.slots)) A.slots[name] = SERIES.find(c => !Object.entries(A.slots).some(([n, used]) => used === c && A.compare.includes(n)));
    return cssVar(A.slots[name]);
  };
  const full = A.compare.length >= SERIES.length;
  el.innerHTML = `<div class="title"><h1>Latent analysis</h1></div>
    <div class="models">
      <div class="grp"><span class="caps">Model</span><select id="model" aria-label="Model to analyse">${world.map(r => `<option${r.name === me.name ? ' selected' : ''}>${esc(r.name)}</option>`).join('')}</select><span class="muted">${esc([env, method(me)].filter(Boolean).join(', '))}</span></div>
      ${chosen.data ? `<div class="grp"><span class="caps">Compare with</span><details class="many" id="pickmany"><summary>${A.compare.length ? A.compare.map(n => `<i class="key" style="background:${colour(n)}"></i>`).join('') + `${A.compare.length} model${A.compare.length === 1 ? '' : 's'}` : 'none'}</summary>
        <div class="menu">${same.length ? same.map(r => { const on = A.compare.includes(r.name), off = !r.analysis || (full && !on);
          return `<label class="${off ? 'off' : ''}"><input type="checkbox" value="${esc(r.name)}"${on ? ' checked' : ''}${off ? ' disabled' : ''}>${esc(r.name)}${r.analysis ? '' : ', no analysis yet'}${on ? `<i class="key" style="background:${colour(r.name)}"></i>` : ''}</label>`; }).join('') : `<label class="off">no other model on ${esc(env)}</label>`}</div></details></div>` : ''}
    </div><div id="body"></div>`;
  $('#model', el).onchange = e => location.hash = '#analysis/' + encodeURIComponent(e.target.value);
  $('.menu', el)?.addEventListener('change', e => {
    const name = e.target.value;
    A.compare = e.target.checked ? [...A.compare, name] : A.compare.filter(n => n !== name);
    if (!e.target.checked) delete A.slots[name];
    renderAnalysis(el, data, chosen);
    $('#pickmany', el).open = true;
  });
  const body = $('#body', el);
  if (!chosen.data) {
    body.innerHTML = `<section class="empty"><p>No analysis for ${esc(me.name)} yet.</p></section>`;
    return;
  }

  const base = chosen.data, shown = [{ name: me.name, run: me, data: base }, ...A.compare.map(n => ({ name: n, run: run(n), data: analyses.get(n) }))];
  const P = prepare(base, shown), names = base.names;
  const horizons = [...new Set(P.models.flatMap(m => Object.keys(m.data.metrics).flatMap(k => /^rollout_r2_h(\d+)$/.exec(k)?.[1] ?? [])))].map(Number).sort((a, b) => a - b);
  if (A.axes.length !== 3 || !A.axes.every(a => a === '' || names.includes(a))) A.axes = [names[0], names[1], names[2] ?? ''];
  const flat = () => A.mode === 'state' && !A.axes[2];
  if (flat()) A.rot = { yaw: 0, pitch: 0 };
  body.innerHTML = `<section class="tool"><div class="th"><h2>Latent space</h2><div class="seg" id="mode" role="group" aria-label="Axes"><button data-m="state" aria-pressed="${A.mode === 'state'}">mapped to state</button><button data-m="pca" aria-pressed="${A.mode === 'pca'}">principal components</button></div></div>
      <div class="ctl">${A.mode === 'state' ? `<span class="caps">Axes</span>${['across', 'up', 'depth'].map((role, i) => `<select class="axis" data-i="${i}" aria-label="${role}">${i === 2 ? `<option value=""${A.axes[2] ? '' : ' selected'}>none</option>` : ''}${names.map(k => `<option value="${esc(k)}"${A.axes[i] === k ? ' selected' : ''}>${esc(words(k))}</option>`).join('')}</select>`).join('')}` : ''}
        <span class="grow"></span><label class="muted"><input type="checkbox" id="paths"${A.paths ? ' checked' : ''}> episode paths</label></div>
      <div class="panels">${[P.truth, ...P.models].map((m, i) => `<div class="panel${i === 1 ? ' primary' : ''}"><div class="lab"><i class="key" style="background:${m.truth ? 'transparent' : colour(m.name)}"></i><span class="name">${esc(m.name)}</span><span class="st">${m.truth ? 'true state' : esc(method(m.run))}</span></div>
        <div class="cloud"><canvas data-i="${i}" tabindex="0" role="img" aria-label="${esc(m.name)}, held-out frames. Drag or use the arrow keys to turn every panel."></canvas></div>
        ${m.truth ? '<div class="frame" hidden></div>' : A.mode === 'state' ? `<dl class="r2">${A.axes.filter(Boolean).map(k => `<div><dt>R² ${esc(words(k))}</dt><dd class="num">${m.data.r2[k] == null ? 'none' : m.data.r2[k].toFixed(2)}</dd></div>`).join('')}</dl>` : ''}</div>`).join('')}</div></section>
    <section class="tool"><h2>Spectrum</h2><div class="spec"></div></section>
    <section class="tool"><h2>Numbers</h2><table class="nums"><thead><tr><th></th>${P.models.map(m => `<th class="n"><i class="key" style="background:${colour(m.name)}"></i> ${esc(m.name)}</th>`).join('')}<th>What it measures</th></tr></thead>
      <tbody>${[...planRows(P.models.map(m => m.run)).map(([name, get, why]) => [esc(name), m => get(m.run), pct, why]),
        ['state probe R²', m => m.data.metrics.r2, r2f, 'How well a linear map reads the state from the latent of a held-out frame. 1 is exact.'],
        ['matched Pearson', m => m.data.metrics.matched_pearson, r2f, 'How closely one latent dimension follows each factor of variation, a different one for each. 1 is one factor per dimension. Low beside a high state probe R² means the factors are mixed, which is expected of LeWM.'],
        ...horizons.flatMap(h => { const n = `${h} step${h === 1 ? '' : 's'}`; return [
          [`state probe R² after ${n}`, m => m.data.metrics['rollout_r2_h' + h], r2f, `The same probe on latents rolled out ${n}. It moves with the frames scored, so read the row below.`],
          [`R² lost after ${n}`, m => m.data.metrics['rollout_r2_drop_h' + h], r2f, 'The R² from the true latents of those frames, less the row above. 0 means the rollout lost nothing.']]; }),
        ['surprise AUC', m => m.data.metrics.surprise_auc, r2f, 'How often a wrong action surprises the model more than the one taken. 0.5 is chance.'],
        ['distance alignment', m => m.data.metrics.distance_alignment, r2f, 'Rank correlation of latent and state distances to a goal. At 1 the latent orders frames as the state does.'],
        ['linear dynamics R²', m => m.data.metrics.linear_dynamics_r2, r2f, 'How much of the next latent a linear map of latent and action predicts. About 0 when copying the last latent does as well.'],
        ['inverse dynamics R²', m => m.data.metrics.inverse_dynamics_r2, r2f, 'How well a linear map reads the action from two successive latents.'],
        ['straightness', m => m.data.metrics.straightness, r2f, 'Mean cosine between successive steps of an episode. 1 is a straight path, about -0.5 frames in random order.'],
        ['smoothness', m => m.data.metrics.smoothness, r2f, 'Near 1 when the latent barely moves between steps. A collapsed latent scores near 1 too, so higher is not always better.'],
        ['effective rank', m => m.data.metrics.effective_rank, fmt, 'How many directions the latents spread over. A low number is a sign of collapse.'],
        ['variance in first 3 components', m => m.data.metrics.top3_variance, pct, 'Share of the variance on the first three principal components.'],
        ['distance from a standard normal', m => m.data.metrics.gaussian_distance, fmt, 'The SIGReg statistic of held-out frames, without its factor of the batch size. 0 is a standard normal, 0.40 a latent collapsed to 0. A finite sample never reaches 0.'],
        ['isotropy', m => m.data.metrics.isotropy, r2f, 'How evenly the variance is spread over the dimensions. 1 is the same in every direction. It does not see how large the variance is.'],
        ['trustworthiness', m => m.data.metrics.trustworthiness, r2f, 'Whether frames that are close in the latents are close in the factors of variation. 1 if they always are, about 0.5 if the two are unrelated.'],
        ['continuity', m => m.data.metrics.continuity, r2f, 'Whether frames that are close in the factors of variation are close in the latents. 1 if they always are, about 0.5 if the two are unrelated.']]
        .map(([name, get, f, why]) => `<tr><td>${name}</td>${P.models.map(m => { const v = get(m); return v == null ? '<td class="n miss">none</td>' : `<td class="n">${f(v)}</td>`; }).join('')}<td class="why">${why}</td></tr>`).join('')}</tbody></table></section>`;

  const index = k => names.indexOf(k), pick = row => row && A.axes.map(k => k ? row[index(k)] : 0);
  const points = m => m.truth || A.mode === 'state' ? m.state.map(pick) : m.pca;
  const project = (p, size) => {
    const { yaw, pitch } = A.rot, cy = Math.cos(yaw), sy = Math.sin(yaw), cp = Math.cos(pitch), sp = Math.sin(pitch);
    const x = p[0] * cy + p[2] * sy, z = -p[0] * sy + p[2] * cy, y = p[1] * cp - z * sp, scale = size * .32;
    return [size / 2 + x * scale, size / 2 - y * scale, p[1] * sp + z * cp];
  };
  const panels = [...el.querySelectorAll('.cloud canvas')].map(canvas => ({ canvas, m: [P.truth, ...P.models][canvas.dataset.i], placed: [] }));
  const draw = panel => {
    const { canvas, m } = panel, ratio = devicePixelRatio || 1, size = canvas.clientWidth, g = canvas.getContext('2d');
    if (canvas.width !== Math.round(size * ratio)) canvas.width = canvas.height = Math.round(size * ratio);
    g.setTransform(ratio, 0, 0, ratio, 0, 0); g.clearRect(0, 0, size, size);
    g.font = `10px ${cssVar('--font')}`; g.lineWidth = 1;
    const onState = m.truth || A.mode === 'state';
    // draw the axes in the top-left corner.
    const arms = [0, 1, 2].filter(a => !onState || A.axes[a]).map(a => {
      const end = [0, 0, 0]; end[a] = 1;
      const b = project(end, 40), dx = b[0] - 20, dy = b[1] - 20, name = onState ? words(A.axes[a]) : 'pc' + (a + 1), w = g.measureText(name).width;
      return { dx, dy, name, lx: dx >= 0 ? dx + 3 : dx - 3 - w, ly: dy >= 0 ? dy + 9 : dy - 3 };
    });
    const ox = 2 - Math.min(0, ...arms.flatMap(a => [a.dx, a.lx])), oy = 2 - Math.min(0, ...arms.flatMap(a => [a.dy, a.ly - 8]));
    g.strokeStyle = g.fillStyle = cssVar('--ink-3'); g.globalAlpha = .75;
    for (const a of arms) { g.beginPath(); g.moveTo(ox, oy); g.lineTo(ox + a.dx, oy + a.dy); g.stroke(); g.fillText(a.name, ox + a.lx, oy + a.ly); }
    const pts = points(m);
    panel.placed = pts.flatMap((p, i) => p ? [[project(p, size), i]] : []).sort((a, b) => a[0][2] - b[0][2]);
    g.globalAlpha = .4; g.fillStyle = m.truth ? cssVar('--ink-3') : colour(m.name);
    for (const [[x, y]] of panel.placed) { g.beginPath(); g.arc(x, y, 1.6, 0, 6.3); g.fill(); }
    if (A.paths) {
      g.strokeStyle = cssVar('--ink'); g.lineJoin = 'round';
      for (const path of P.paths) {
        const steps = path.flatMap(i => pts[i] ? [project(pts[i], size)] : []);
        if (steps.length < 2) continue;
        const smooth = steps.map((_, i) => { const w = steps.slice(Math.max(0, i - 2), i + 3); return [w.reduce((s, q) => s + q[0], 0) / w.length, w.reduce((s, q) => s + q[1], 0) / w.length]; });
        g.globalAlpha = .75; g.beginPath(); smooth.forEach(([x, y], i) => i ? g.lineTo(x, y) : g.moveTo(x, y)); g.stroke();
        g.globalAlpha = 1;
        const [sx, sy] = smooth[0], [ex, ey] = last(smooth);
        g.fillStyle = cssVar('--bg'); g.beginPath(); g.arc(sx, sy, 2.5, 0, 6.3); g.fill(); g.stroke();
        g.fillStyle = cssVar('--ink'); g.beginPath(); g.arc(ex, ey, 2.5, 0, 6.3); g.fill();
      }
    }
    g.globalAlpha = 1;
    const tip = canvas.closest('.panel').querySelector('.frame');
    if (tip) {
      tip.hidden = A.hover == null;
      if (A.hover != null) tip.innerHTML = `<div><span>episode</span><b>${base.frames.episode[A.hover]}</b><span>step</span><b>${base.frames.step[A.hover]}</b></div>`;
    }
  };
  const drawAll = () => panels.forEach(draw);
  for (const panel of panels) {
    const c = panel.canvas;
    let drag = null;
    const turn = (yaw, pitch) => { A.rot.yaw += yaw; A.rot.pitch = Math.max(-1.5, Math.min(1.5, A.rot.pitch + pitch)); drawAll(); };
    c.onpointerdown = e => { drag = [e.clientX, e.clientY]; A.held = true; c.setPointerCapture(e.pointerId); };
    c.onpointerup = c.onpointercancel = () => { drag = null; A.held = false; };
    c.onpointermove = e => {
      if (drag) { turn((e.clientX - drag[0]) * .01, (e.clientY - drag[1]) * .01); drag = [e.clientX, e.clientY]; return; }
      const b = c.getBoundingClientRect(), x = e.clientX - b.left, y = e.clientY - b.top;
      let best = null, bd = 14 * 14;
      for (const [[px, py], i] of panel.placed) { const d = (px - x) ** 2 + (py - y) ** 2; if (d <= bd) { bd = d; best = i; } }
      if (best !== A.hover) { A.hover = best; drawAll(); }
    };
    c.onpointerleave = () => { if (A.hover != null) { A.hover = null; drawAll(); } };
    c.onkeydown = e => { const t = { ArrowLeft: [-.1, 0], ArrowRight: [.1, 0], ArrowUp: [0, -.1], ArrowDown: [0, .1] }[e.key]; if (t) { e.preventDefault(); turn(...t); } };
  }
  $('#paths', el).onchange = e => { A.paths = e.target.checked; drawAll(); };
  $('#mode', el).onclick = e => { if (e.target.dataset.m) { A.mode = e.target.dataset.m; if (!flat() && !A.rot.yaw && !A.rot.pitch) A.rot = { yaw: -.6, pitch: .35 }; renderAnalysis(el, data, chosen); } };
  for (const s of el.querySelectorAll('select.axis')) s.onchange = () => {
    A.axes[+s.dataset.i] = s.value;
    if (!flat() && !A.rot.yaw && !A.rot.pitch) A.rot = { yaw: -.6, pitch: .35 };
    renderAnalysis(el, data, chosen);
  };
  spectrum($('.spec', el), P.models, colour);
  drawAll();

  // rotate the clouds slowly. Pause while dragging.
  let frame = null, then = null;
  const still = matchMedia('(prefers-reduced-motion: reduce)');
  const spin = now => {
    if (then != null && !A.held && !still.matches && !flat()) { A.rot.yaw += (now - then) * .00025; drawAll(); }
    then = now; frame = requestAnimationFrame(spin);
  };
  frame = requestAnimationFrame(spin);
  addEventListener('resize', drawAll);
  A.stop = () => { cancelAnimationFrame(frame); removeEventListener('resize', drawAll); };
}

function spectrum(host, models, colour) {
  const N = Math.max(...models.map(m => m.data.variance.length)), W = 680, H = 290, L = 44, R = 150, T = 20, B = 40, FLOOR = 1e-4;
  const X = i => L + i / Math.max(1, N - 1) * (W - L - R), Y = v => T + (-Math.log10(Math.max(v, FLOOR)) / 4) * (H - T - B);
  let svg = `<svg viewBox="0 0 ${W} ${H}" role="img" aria-label="Share of variance per principal component, ${models.map(m => m.name).join(', ')}">`;
  for (const v of [1, .1, .01, .001, FLOOR]) svg += `<line class="gl${v === FLOOR ? ' base' : ''}" x1="${L}" x2="${W - R}" y1="${Y(v)}" y2="${Y(v)}"/><text x="${L - 8}" y="${Y(v) + 4}" text-anchor="end">${+(v * 100).toPrecision(1)}%</text>`;
  for (const i of [...new Set([0, 1, 2, 3, 4].map(q => Math.round(q / 4 * (N - 1))))]) svg += `<text x="${X(i)}" y="${H - B + 16}" text-anchor="middle">${i + 1}</text>`;
  svg += `<text x="${(L + W - R) / 2}" y="${H - 4}" text-anchor="middle">principal component</text><text x="${L - 8}" y="${T - 10}" text-anchor="end">variance</text>`;
  const ends = [];
  for (const m of models) {
    // cut each line where it reaches the floor.
    const v = m.data.variance, stop = v.findIndex(x => x < FLOOR), kept = v.slice(0, stop < 0 ? v.length : stop + 1);
    svg += `<polyline class="ln" style="stroke:${colour(m.name)}" points="${kept.map((x, i) => `${X(i)},${Y(x)}`).join(' ')}"/>`;
    ends.push([Y(last(kept)), m.name, kept.length - 1]);
  }
  // space the labels 15px apart, above the axis numbers.
  ends.sort((a, b) => a[0] - b[0]);
  for (let i = 1; i < ends.length; i++) ends[i][0] = Math.max(ends[i][0], ends[i - 1][0] + 15);
  for (let i = ends.length - 1; i >= 0; i--) ends[i][0] = Math.min(ends[i][0], i === ends.length - 1 ? Y(FLOOR) - 8 : ends[i + 1][0] - 15);
  for (const [y, name, at] of ends) svg += `<text class="end" x="${X(at) + 8}" y="${y + 4}">${esc(name)}</text>`;
  host.innerHTML = svg + `<line class="gl xh" x1="0" x2="0" y1="${T}" y2="${H - B}" visibility="hidden"/></svg><div class="tip" hidden></div>`;
  const s = $('svg', host), tip = $('.tip', host), xh = $('.xh', host);
  s.onpointermove = e => {
    const b = s.getBoundingClientRect(), i = Math.max(0, Math.min(N - 1, Math.round(((e.clientX - b.left) / b.width * W - L) / (W - L - R) * (N - 1))));
    xh.setAttribute('x1', X(i)); xh.setAttribute('x2', X(i)); xh.setAttribute('visibility', 'visible');
    tip.hidden = false; tip.style.left = X(i) / W * b.width + 12 + 'px';
    tip.innerHTML = `<div><span>component ${i + 1}</span></div>` + models.map(m => { const v = m.data.variance[i]; return `<div><i class="key" style="background:${colour(m.name)}"></i><span>${esc(m.name)}</span><b>${v == null ? 'none' : v < FLOOR ? 'under 0.01%' : (v * 100).toFixed(2) + '%'}</b></div>`; }).join('');
  };
  s.onpointerleave = () => { tip.hidden = true; xh.setAttribute('visibility', 'hidden'); };
}

document.addEventListener('click', e => { const d = $('#pickmany'); if (d?.open && !d.contains(e.target)) d.open = false; });

let leave = null;
async function route() {
  leave?.(); leave = null;
  const [page, arg] = (location.hash.slice(1) || 'runs').split('/'), el = $('#main'), here = location.hash;
  for (const a of document.querySelectorAll('nav a')) a.toggleAttribute('aria-current', a.hash === (['compare', 'rollouts', 'analysis'].includes(page) ? '#' + page : '#runs'));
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
      const retry = setTimeout(route, 2000); leave = () => clearTimeout(retry);
      return;
    }
    const update = renderRollouts(el, names, name, d);
    const timer = setInterval(async () => {
      const next = await fetchRollouts();
      if (location.hash !== here || !next) return;
      if (next.steps.length < d.steps.length || next.goal !== d.goal) route();
      else if (next.steps.length > d.steps.length) update(d = next);
    }, 2000);
    leave = () => { clearInterval(timer); clearInterval(R.timer); clearInterval(R.etimer); R.timer = R.etimer = null; };
    return;
  }
  if (page === 'analysis') {
    document.title = 'Latent analysis, jepa-playground';
    let shown = null;
    const load = async () => {
      const text = await get('/api/runs').catch(() => null);
      if (location.hash !== here || !text) return;
      const data = JSON.parse(text), world = data.runs.filter(r => r.kind === 'world');
      if (!world.length) { el.innerHTML = `<div class="title"><h1>Latent analysis</h1></div><p class="muted">No world models in ${esc(data.root)}</p>`; return; }
      const name = arg ? decodeURIComponent(arg) : (world.find(r => r.analysis) ?? world[0]).name, me = world.find(r => r.name === name);
      if (!me) { el.innerHTML = `<div class="title"><h1>Latent analysis</h1></div><p class="muted">No world model named ${esc(name)}</p>`; return; }
      // refetch an analysis only when its result changes.
      const stamp = r => JSON.stringify([r.analysis, r.results.analysis]), key = JSON.stringify(world.map(r => [r.name, stamp(r), r.results.plan]));
      if (key === shown) return;
      await Promise.all(world.filter(r => r.analysis && analyses.get(r.name)?.stamp !== stamp(r)).map(async r => {
        const d = JSON.parse(await get(`/api/runs/${encodeURIComponent(r.name)}/analysis`).catch(() => null) || 'null');
        if (d) analyses.set(r.name, Object.assign(d, { stamp: stamp(r) }));
      }));
      if (location.hash !== here) return;
      shown = key;
      renderAnalysis(el, data, { name, data: me.analysis ? analyses.get(name) : null });
    };
    const timer = setInterval(load, 5000);
    leave = () => { clearInterval(timer); A.stop?.(); };
    await load();
    return;
  }
  const cmp = page === 'compare', col = cmp && KINDS[S.kind].cols.find(c => c.k === arg && !c.scalar);
  if (col) S.metric[S.kind] = arg;
  document.title = `${cmp ? 'Compare' : 'Runs'}, jepa-playground`;
  let shown = null;
  const load = async () => {
    const text = await get('/api/runs').catch(() => null);
    if (location.hash !== here || !text) return;
    const data = JSON.parse(text), key = JSON.stringify(data.runs.map(r => ({ ...r, age: statusText(r) })));
    if (key === shown) return cmp && S.refresh?.();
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
