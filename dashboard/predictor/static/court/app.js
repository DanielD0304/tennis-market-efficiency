'use strict';
const $ = (id) => document.getElementById(id);
const paths = {
  winner: 'M4 13l5 5L20 6',
  court: 'M2 5h20v14H2zM12 5v14M2 8h20M2 16h20M6 8v8M18 8v8',
  trend: 'M3 19V5M3 19h18M6 14l5-5 4 3 6-7M16 5h5v5',
  pulse: 'M2 12h5l3-9 4 18 3-9h5',
  spark: 'M10 3Q10 12 2 13Q10 14 10 22Q11 14 19 13Q11 12 10 3ZM19 2v6m-3-3h6',
  calendar: 'M5 5h14q2 0 2 2v12q0 2-2 2H5q-2 0-2-2V7q0-2 2-2ZM3 10h18M7 3v4M17 3v4',
  refresh: 'M21 10a9 9 0 0 0-15-5L3 8M3 3v5h5m-5 6a9 9 0 0 0 15 5l3-3m0 5v-5h-5',
  left: 'M15 6l-6 6 6 6',
  right: 'M9 6l6 6-6 6',
  arrow: 'M4 12h16m-6-6 6 6-6 6',
  star: 'm12 2 3.1 6.5 7.1 1-5.1 5 1.2 7-6.3-3.3-6.3 3.3 1.2-7-5.1-5 7.1-1z',
  search: 'M18 10.5a7.5 7.5 0 1 1-15 0 7.5 7.5 0 1 1 15 0ZM16 16l5 5',
  filter:
    'M3 7h3m5 0h10M3 17h10m5 0h3M11 7a2.5 2.5 0 1 1-5 0 2.5 2.5 0 1 1 5 0ZM18 17a2.5 2.5 0 1 1-5 0 2.5 2.5 0 1 1 5 0Z',
  close: 'M6 6l12 12M6 18 18 6',
};
const icon = (name) =>
  `<svg aria-hidden="true" class="icon" viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="1.85" stroke-linecap="round" stroke-linejoin="round"><path d="${paths[name]}"/></svg>`;
document.querySelectorAll('[data-icon]').forEach((el) => (el.outerHTML = icon(el.dataset.icon)));
const countries = Object.fromEntries(
  'USAus GBRgb GERde SUIch FRAfr ESPes ITAit PORpt ARGar BRAbr AUSau RUSru CHNcn JPNjp TPEtw KORkr CANca BELbe NEDnl AUTat NZLnz POLpl DENdk SWEse NORno FINfi GREgr CZEcz SVKsk SLOsi CROhr SRBrs BIHba MNEme ROMro ROUro HUNhu UKRua BLRby BULbg TURtr KAZkz UZBuz GEOge ISRil RSAza EGYeg INDin THAth VIEvn PHIph MASmy SGPsg HKGhk INAid PAKpk CHLcl PERpe COLco ECUec MEXmx URYuy VENve PARpy BOLbo DOMdo PURpr CRCcr GUAgt TUNtn MARma IRLie ISLis LUXlu LATlv LTUlt ESTee ANDad MONmc CYPcy MKDmk MDAmd ARMam AZEaz KENke NGRng ZIMzw IRIir LBNlb UAEae ALGdz QATqa TGOtg MLTmt HAIht'
    .split(' ')
    .map((s) => [s.slice(0, 3), s.slice(3)]),
);
const esc = (s) =>
  String(s ?? '')
    .replaceAll('&', '&amp;')
    .replaceAll('<', '&lt;')
    .replaceAll('>', '&gt;')
    .replaceAll('"', '&quot;');
const norm = (s) =>
  s
    .normalize('NFD')
    .toLowerCase()
    .replace(/[^a-z0-9]/g, '');
const flag = (c) => (countries[c] ? `<i class="flag ${countries[c]}" title="${esc(c)}"></i>` : '');
const today = document.body.dataset.today;
const dayOffset = (day, n) => new Date(Date.parse(day) + n * 86400000).toISOString().slice(0, 10);
const format = (day, long = false) =>
  new Date(day).toLocaleDateString('en-GB', {
    timeZone: 'UTC',
    day: 'numeric',
    month: 'short',
    ...(long ? { year: 'numeric' } : {}),
  });
const age = (day) => {
  const days = Math.max(0, Math.round((Date.parse(today) - Date.parse(day)) / 86400000));
  return days === 0 ? 'Up to date' : days === 1 ? '1 day' : days + ' days';
};
const dateLabel = (day) =>
  day === today ? 'Today' : day === dayOffset(today, 1) ? 'Tomorrow' : format(day, true);
const done = (r) => ['Final', 'RET', 'W/O'].includes(r.status);
const uid = (r) => [r.date, r.tour, ...[norm(r.a), norm(r.b)].sort()].join('/');
const read = (k) => {
  try {
    return JSON.parse(localStorage.getItem('court-' + k)) || {};
  } catch {
    return {};
  }
};
function store(k, obj) {
  try {
    localStorage.setItem('court-' + k, JSON.stringify(obj));
  } catch {
    $('notice').textContent = 'Browser storage is unavailable. Changes last only for this visit.';
  }
}
const saved = read('saved'),
  snapshots = read('forecasts');
let historyRows = [],
  feed = [],
  all = [],
  visible = [],
  spotlight = [],
  slide = 0,
  limit = 20;
let tab = 'All',
  source = '',
  feedError = '',
  historyError = '',
  updated = '',
  ready = false;
const minDay = dayOffset(today, -364);
$('date').min = minDay;
$('date').max = dayOffset(today, 7);
$('date').value = today;

function remember(rows) {
  for (const id in snapshots) if (id.slice(0, 10) < minDay) delete snapshots[id];
  for (const r of rows) {
    const id = uid(r);
    if (r.status === 'Upcoming' && r.p != null) snapshots[id] = { a: norm(r.a), p: r.p };
    const snap = snapshots[id];
    if (snap && r.status !== 'Upcoming') {
      r.p = snap.a === norm(r.a) ? snap.p : 1 - snap.p;
      r.recorded = true;
    }
  }
  store('forecasts', snapshots);
}
const pct = (p) => Math.round(100 * p);
function pair(r, hero = false, index = null) {
  return (
    '<div class="pair">' +
    ['a', 'b']
      .map((side, i) => {
        const p = i ? 1 - r.p : r.p;
        const value =
          hero && r.p != null
            ? `<b class="${p > 0.5 ? 'pick' : ''}">${i ? 100 - pct(r.p) : pct(r.p)}%</b>`
            : '';
        const winner =
          !i && done(r) ? '<span class="winner" title="Winner">' + icon('winner') + '</span>' : '';
        const name = flag(r['c' + side]) + esc(r[side]) + winner + value;
        if (index != null && !i)
          return `<button class="player opener" data-open="${index}" aria-label="View ${esc(r.a)} vs ${esc(r.b)}">${name}</button>`;
        return `<div class="player">${name}</div>`;
      })
      .join('') +
    '</div>'
  );
}
function odds(p) {
  if (p == null) return '<div class="muted">Unavailable</div>';
  const n = pct(p);
  return `<div class="odds"><div class="split"><span class="${p >= 0.5 ? 'high' : ''}">${n}%</span><span class="${p < 0.5 ? 'high' : ''}">${100 - n}%</span></div>
    <div class="track"><i class="${p >= 0.5 ? 'fav' : ''}" style="flex:${n}"></i><i class="${p < 0.5 ? 'fav' : ''}" style="flex:${100 - n}"></i></div></div>`;
}
function showSpot() {
  const r = spotlight[slide];
  document.querySelector('.arrows').hidden = spotlight.length < 2;
  if (!r) {
    $('spot').innerHTML =
      '<div class="eyebrow">Match spotlight</div><h2>No matching fixtures</h2><button class="details" id="latest">View recent results</button>';
    $('latest').onclick = () => {
      clearFilters();
      chooseTab('Finished');
    };
    return;
  }
  const fixture = [
    r.tour.toUpperCase() + ' ' + r.event,
    r.round,
    done(r) ? r.status : dateLabel(r.date) + ' ' + r.time,
  ]
    .filter(Boolean)
    .join(' · ');
  $('spot').innerHTML = `<div><div class="eyebrow">Match spotlight</div><small>${esc(fixture)}</small></div>
  ${pair(r, true)}<button class="details" id="show">Match details ${icon('arrow')}</button>`;
  $('show').onclick = () => details(r);
}
$('forward').onclick = () => {
  slide = (slide + 1) % spotlight.length;
  showSpot();
};
$('back').onclick = () => {
  slide = (slide + spotlight.length - 1) % spotlight.length;
  showSpot();
};
function focusDay() {
  const date = $('date').value;
  $('day').textContent =
    date === today ? 'Today, ' + format(today, true) : date ? format(date, true) : 'All dates';
  $('prev').disabled = date === minDay;
  $('next').disabled = date === $('date').max;
  filter();
  const candidates = visible.slice(0, 40);
  spotlight = candidates
    .filter((r) => r.p != null)
    .sort(
      (a, b) =>
        Number(done(a)) - Number(done(b)) ||
        (a.date === b.date ? Number(b.level !== 'itf') - Number(a.level !== 'itf') : 0),
    )
    .slice(0, 8);
  if (!spotlight.length) spotlight = candidates.slice(0, 8);
  slide = 0;
  if (ready) showSpot();
}
function score(r) {
  const sets = [...r.score.matchAll(/(\d+)-(\d+)/g)];
  if (!sets.length) return '<div class="noscore muted">' + esc(r.score || '—') + '</div>';
  return `<div class="score" title="${esc(r.score)}"><span>${sets.map((s) => s[1]).join('  ')}</span><span>${sets.map((s) => s[2]).join('  ')}</span></div>`;
}
function row(r, i) {
  const isSaved = !!saved[uid(r)];
  const label = done(r) ? r.status : r.status === 'Upcoming' ? r.time : r.status;
  const meta = [r.round, r.surface].filter(Boolean).join(' · ');
  return `<div class="grid row">
    <div class="when"><strong>${esc(label)}</strong><small>${dateLabel(r.date)}</small></div>
    ${pair(r, false, i)}
    <div class="event"><span class="tour ${r.tour === 'wta' ? 'wta' : ''}">${esc(r.tour.toUpperCase())}</span><strong>${esc(r.event)}</strong><small>${esc(meta || r.level)}</small></div>
    ${odds(r.p)}${score(r)}
    <button class="save ${isSaved ? 'on' : ''}" aria-label="Save ${esc(r.a)} vs ${esc(r.b)}" aria-pressed="${isSaved}" data-save="${i}">${icon('star')}</button></div>`;
}
function render() {
  $('list').innerHTML =
    visible.slice(0, limit).map(row).join('') ||
    `<div class="empty">${tab === 'Saved' ? 'Star a match to save it here.' : 'No matching fixtures or scores.'}<button class="link" id="reset">Browse all matches</button></div>`;
  if ($('reset'))
    $('reset').onclick = () => {
      clearFilters();
      chooseTab('All', true);
    };
  $('more').hidden = visible.length <= limit;
  $('count').textContent =
    Math.min(limit, visible.length) + ' of ' + visible.length.toLocaleString('en-US') + ' matches';
}
function filter() {
  if (!ready) return;
  const q = norm($('query').value),
    date = $('date').value;
  const tour = $('tour').value.toLowerCase(),
    level = $('level').value,
    surface = $('surface').value;
  const scores = $('scores').checked;
  $('filters').classList.toggle('used', !!(tour || level || surface || scores || $('sort').selectedIndex));
  visible = all.filter(
    (r) =>
      (!date || r.date === date) &&
      (!tour || r.tour === tour) &&
      (!level || level === r.level) &&
      (!surface || r.surface === surface) &&
      (!scores || (done(r) && /\d+-\d+/.test(r.score))) &&
      (tab === 'All' ||
        (tab === 'Saved' ? saved[uid(r)] : tab === 'Finished' ? done(r) : r.status === 'Upcoming')) &&
      (!q || (r.searchKey ??= norm(r.a + ' ' + r.b + ' ' + r.event)).includes(q)),
  );
  const sort = $('sort').selectedIndex;
  if (sort)
    visible.sort((a, b) =>
      a.p == null
        ? Number(b.p != null)
        : b.p == null
          ? -1
          : (sort === 1 ? -1 : 1) * (Math.abs(a.p - 0.5) - Math.abs(b.p - 0.5)),
    );
  limit = 20;
  render();
}
function chooseTab(value, browse = false) {
  tab = value;
  if (value === 'Upcoming') $('scores').checked = false;
  document
    .querySelectorAll('[data-tab]')
    .forEach((b) => b.classList.toggle('active', b.dataset.tab === tab));
  $('date').value = value === 'All' && !browse ? today : '';
  focusDay();
}
function clearFilters() {
  ['tour', 'surface', 'level', 'sort'].forEach((id) => ($(id).selectedIndex = 0));
  $('query').value = '';
  $('scores').checked = false;
  focusDay();
}
$('list').onclick = (e) => {
  const button = e.target.closest('button');
  if (!button) return;
  if (button.dataset.open != null) details(visible[button.dataset.open]);
  if (button.dataset.save != null) {
    const id = uid(visible[button.dataset.save]);
    if (saved[id]) delete saved[id];
    else saved[id] = true;
    store('saved', saved);
    if (tab === 'Saved') focusDay();
    else {
      button.classList.toggle('on', !!saved[id]);
      button.setAttribute('aria-pressed', !!saved[id]);
    }
  }
};
$('more').onclick = () => {
  limit += 30;
  render();
};
$('clear').onclick = clearFilters;
$('filters').onclick = () => {
  $('options').hidden = !$('options').hidden;
  $('filters').setAttribute('aria-expanded', !$('options').hidden);
};
$('options').onchange = (event) => {
  if (event.target === $('scores') && $('scores').checked && tab === 'Upcoming') chooseTab('Finished');
  else focusDay();
};
$('query').oninput = () => {
  if ($('query').value && $('date').value === today) {
    $('date').value = '';
    focusDay();
  } else focusDay();
};
document.querySelectorAll('[data-tab]').forEach((b) => (b.onclick = () => chooseTab(b.dataset.tab)));
function changeDay(delta) {
  const date = dayOffset($('date').value || today, delta);
  chooseTab('All');
  $('date').value = date;
  focusDay();
}
$('prev').onclick = () => changeDay(-1);
$('next').onclick = () => changeDay(1);
$('date').onchange = () => {
  if ($('date').validity.valid) changeDay(0);
};

function modal(html) {
  $('detail').innerHTML = html;
  $('dialog').showModal();
}
$('dialog').onclick = (e) => {
  if (e.target === $('dialog')) $('dialog').close();
};
function details(r) {
  const summary = [format(r.date, true), r.time, r.round, r.surface].filter(Boolean).join(' · ');
  const reason = r.recorded
    ? 'Elo2 forecast saved in this browser before the scheduled start.'
    : r.p == null
      ? done(r)
        ? 'No pre-match forecast recorded.'
        : 'Forecast unavailable. Both players need matching history and a future start.'
      : done(r)
        ? 'Historical Elo2 replay using ratings before this match.'
        : 'Elo2 estimate from the latest local results.' +
          (!r.surface ? ' Court unknown. No surface history applied.' : '');
  modal(`<h2>${esc(r.event)}</h2><div class="muted">${esc(summary)}</div>
    ${pair(r)}${odds(r.p)}
    <p>${esc(reason)}</p>
    ${r.market ? `<p>${esc(r.market[1])} · Margin removed<br>${pct(r.market[0])}% / ${100 - pct(r.market[0])}%</p>` : ''}
    ${done(r) ? `<h3>${esc(r.status)} · ${esc(r.a)} ${r.status === 'W/O' ? 'advanced' : 'won'}</h3><p>${esc(r.score || 'Set scores unavailable')}</p>` : `<h3>${esc(r.status)} · ${esc(r.score)}</h3>`}
    <button class="primary" id="compare">Compare with current model ${icon('arrow')}</button>`);
  $('compare').onclick = () =>
    compare(new URLSearchParams({ a: r.a, b: r.b, surface: r.surface || 'Auto' }));
}
async function compare(params) {
  modal(
    '<h2>Predicting match…</h2><p id="waiting">Loading local model history. The first run can take a few minutes.</p>',
  );
  const waiting = $('waiting');
  try {
    const r = await json('/api/matchup/?' + params);
    if (!waiting.isConnected || !$('dialog').open) return;
    if (r.error) {
      waiting.textContent = r.error;
      $('detail').querySelector('h2').textContent = 'Prediction unavailable';
      return;
    }
    modal(`<h2>${r.model === 'gbdt' ? 'LightGBM' : 'Elo2'} prediction</h2>
      <div class="muted">${esc(r.surface)} · Data through ${format(r.date, true)}</div>
      ${pair(r)}${odds(r.p)}
      <p>Head-to-head · ${esc(r.h2h.join(' – '))}</p>
      ${r.warnings.map((w) => '<p>' + esc(w) + '</p>').join('')}
      <a class="primary" href="/predict/?${esc(params.toString())}">Full player stats ${icon('arrow')}</a>`);
  } catch {
    if (waiting.isConnected) {
      $('detail').querySelector('h2').textContent = 'Prediction unavailable';
      waiting.textContent = 'Check your local model and try again.';
    }
  }
}
$('predict').onclick = () => {
  modal(`<h2>Predict match</h2><p class="muted">Run the project’s LightGBM predictor with your own matchup.</p>
    <form action="/predict/"><label>Player A<input name="a" class="box" list="players" required placeholder="Jannik Sinner"></label>
    <label>Player B<input name="b" class="box" list="players" required placeholder="Carlos Alcaraz"></label>
    <label>Surface<select name="surface"><option>Auto</option><option>Hard</option><option>Clay</option><option>Grass</option><option>Carpet</option></select></label>
    <button class="primary">Predict match ${icon('arrow')}</button><datalist id="players"></datalist></form>`);
  $('detail').querySelector('form').onsubmit = (e) => {
    e.preventDefault();
    compare(new URLSearchParams(new FormData(e.target)));
  };
  const names = [...new Set(all.flatMap((r) => [r.a, r.b]))];
  $('detail').oninput = (e) => {
    const q = norm(e.target.value);
    if ($('players'))
      $('players').innerHTML = names
        .filter((s) => norm(s).includes(q))
        .slice(0, 20)
        .map((s) => `<option value="${esc(s)}">`)
        .join('');
  };
};
const eligible = (r) => r.status === 'Final' && r.p != null && r.p !== 0.5;
const accuracy = (rows) =>
  rows.length ? ((100 * rows.filter((r) => r.p > 0.5).length) / rows.length).toFixed(1) + '%' : '—';
const loss = (rows, market = false) =>
  rows.length
    ? (
        rows.reduce((s, r) => s - Math.log(Math.max(0.000001, market ? r.market[0] : r.p)), 0) / rows.length
      ).toFixed(4)
    : '—';
function chart() {
  const days = Number($('period').value);
  const end = historyRows[0]?.date || today;
  const start = dayOffset(end, 1 - days);
  const rows = historyRows.filter((r) => r.date >= start && eligible(r));
  if (!rows.length) {
    $('chart').textContent = 'No scored predictions in this period.';
    return;
  }
  const sizes = new Map();
  for (const r of rows) {
    const bin = Math.floor((Date.parse(r.date) - Date.parse(start)) / 86400000 / Math.ceil(days / 30));
    if (!sizes.has(bin)) sizes.set(bin, []);
    sizes.get(bin).push(r);
  }
  const points = [...sizes.values()]
    .reverse()
    .map((group) => ({ value: parseFloat(accuracy(group)), label: format(group[0].date) }));
  const values = points.map((p) => p.value);
  const lo = Math.min(...values) - 3,
    hi = Math.max(...values) + 3;
  const bins = [...sizes.keys()].reverse();
  const coords = points.map((p, i) => [
    (400 * bins[i]) / Math.floor((days - 1) / Math.ceil(days / 30)),
    (90 * (hi - p.value)) / (hi - lo),
  ]);
  let path = 'M' + coords[0].join(' ');
  for (let i = 1; i < coords.length; i++) {
    const [x, y] = coords[i],
      [u, v] = coords[i - 1];
    path += ` C${(x + u) / 2} ${v} ${(x + u) / 2} ${y} ${x} ${y}`;
  }
  $('chart').innerHTML =
    `<strong>${accuracy(rows)}</strong><span>${rows.filter((r) => r.p > 0.5).length.toLocaleString('en-US')} of ${rows.length.toLocaleString('en-US')} correct</span>
    <div class="plot"><svg viewBox="0 0 400 90" preserveAspectRatio="none" role="img" aria-label="Elo2 replay accuracy by period, ${Math.min(...values)} to ${Math.max(...values)} percent">
    <defs><linearGradient id="wash" x1="0" y1="0" x2="0" y2="1"><stop stop-color="#4879ff" stop-opacity=".29"/><stop offset="1" stop-color="#4879ff" stop-opacity=".015"/></linearGradient></defs>
    <path d="M0 10h400 M0 45h400 M0 80h400" stroke="#dfe6f2" stroke-dasharray="4 4"/>
    <path d="${path} L${coords.at(-1)[0]} 90H0Z" fill="url(#wash)"/>
    <path d="${path}" fill="none" stroke="#2b61fa" stroke-width="2.8" vector-effect="non-scaling-stroke"/>
    <circle cx="${coords.at(-1)[0]}" cy="${coords.at(-1)[1]}" r="4.8" stroke="white" stroke-width="2" fill="#235bee"/></svg><output hidden></output></div>
    <div class="split">${[0, 0.25, 0.5, 0.75, 1].map((f) => '<span>' + format(dayOffset(start, Math.round((days - 1) * f))) + '</span>').join('')}</div>`;
  const plot = $('chart').querySelector('.plot'),
    tip = plot.querySelector('output');
  plot.onpointermove = (e) => {
    const x = e.clientX - plot.getBoundingClientRect().left;
    const target = (400 * x) / plot.clientWidth;
    const point =
      points[
        coords.reduce(
          (best, xy, i) => (Math.abs(xy[0] - target) < Math.abs(coords[best][0] - target) ? i : best),
          0,
        )
      ];
    if (!point) return;
    tip.hidden = false;
    tip.style.left = Math.min(x, plot.clientWidth - 118) + 'px';
    tip.textContent = point.label + ' · ' + point.value + '%';
  };
  plot.onpointerleave = () => (tip.hidden = true);
}
$('period').onchange = chart;
function reports() {
  const replay = historyRows.filter(eligible);
  const paired = replay.filter((r) => r.market);
  const breakdown = ['atp', 'wta', 'Hard', 'Clay', 'Grass']
    .map((k) => {
      const rows = replay.filter((r) => r.tour === k || r.surface === k);
      return `<tr><td>${k.toUpperCase()}</td><td>${rows.length.toLocaleString('en-US')}</td><td>${accuracy(rows)}</td><td>${loss(rows)}</td></tr>`;
    })
    .join('');
  $('performance').innerHTML = `<h1 class="title">Performance</h1>
    <div class="panel report"><h2>Elo2 · Last 365 days</h2>
    <p>Historical replay, recalculated in match order with up to two years of warm-up data. Accuracy counts higher-probability winners. Ties, retirements and walkovers are excluded.</p>
    <div class="scroll"><table><thead><tr><th>Group</th><th>Matches</th><th>Accuracy</th><th>Log loss</th></tr></thead><tbody>${breakdown}</tbody></table></div></div>
    <div class="panel report"><h2>Model vs. market · Elo2 replay</h2>
    <p>This dashboard replay includes all levels. The research benchmark uses a separate walk-forward test on main-tour matches with sharp market prices.</p>
    <p>${paired.length.toLocaleString('en-US')} matches with both forecasts. Pinnacle or Betfair prices are adjusted to remove the margin. Lower log loss is better.</p>
    <div class="split">Elo2 log loss <b>${loss(paired)}</b></div><div class="split">Market log loss <b>${loss(paired, true)}</b></div></div>`;
  const row = (label, value) => `<div class="split"><span>${label}</span><b>${esc(value)}</b></div>`;
  $('health').innerHTML =
    `<h1 class="title">Data health</h1><div class="panel report"><h2>Local archive</h2>
    ${row('Results file', source || 'Missing')}${row('Latest result', historyRows.length ? format(historyRows[0].date, true) : 'No results')}
    ${row('Archive age', historyRows.length ? age(historyRows[0].date) : 'Unknown')}
    ${row('Matches in the last year', historyRows.length.toLocaleString('en-US'))}
    ${row('Results with scores', historyRows.filter((r) => r.score).length.toLocaleString('en-US'))}
    <p>The dashboard reads the most recently modified match file. Some results use the tournament start date when the match date is unknown. Use the project’s data update command to refresh the archive.</p></div>
    <div class="panel report"><h2>Schedule</h2>${row('Last check', updated || 'Checking…')}${row('Kalshi', feedError || 'Connected')}
    ${row('Scheduled matches', feed.filter((r) => r.status === 'Upcoming').length)}
    ${row('Upcoming forecasts', feed.filter((r) => r.status === 'Upcoming' && r.p != null).length)}
    <p>Coverage depends on listed singles events. Pending means the scheduled start has passed without confirmed match status. Pre-match estimates are stored in this browser. The historical chart uses replay results only.</p></div>`;
}
document.querySelectorAll('[data-page]').forEach(
  (button) =>
    (button.onclick = () => {
      document.querySelectorAll('[data-page]').forEach((b) => {
        b.classList.toggle('active', b === button);
        $(b.dataset.page).hidden = b !== button;
      });
    }),
);
async function json(url) {
  const response = await fetch(url);
  if (!response.ok) throw Error(response.status);
  return response.json();
}
async function load() {
  if ($('refresh').disabled) return;
  $('refresh').disabled = true;
  const [results, schedule] = await Promise.allSettled([
    json('/api/history/'),
    json('/api/schedule/'),
  ]);
  if (results.value) {
    historyRows = results.value.results;
    source = results.value.source;
    historyError = source ? '' : 'Local results file missing.';
  } else if (results.status === 'rejected') historyError = 'Could not read the archive. Try refreshing.';
  updated = new Date().toLocaleTimeString('en-GB', { timeZone: 'Europe/Berlin' }) + ' Berlin';
  if (schedule.value && schedule.value.failed < 12) {
    feed = schedule.value.matches;
    feedError = schedule.value.failed ? 'Partial schedule. Some events are unavailable.' : '';
  } else {
    feed = [];
    feedError = 'Schedule unavailable. Try refreshing.';
  }
  remember(feed);
  const order = { Upcoming: 0, Live: 1, Pending: 2, Final: 3 };
  feed.sort(
    (a, b) =>
      order[a.status] - order[b.status] ||
      (a.date + a.time).localeCompare(b.date + b.time) * (done(a) ? -1 : 1),
  );
  const recent = new Map(historyRows.filter((r) => r.date >= dayOffset(today, -7)).map((r) => [uid(r), r]));
  feed = feed.filter((r) => !done(r) || !recent.has(uid(r)));
  const snapshotDays = new Set(Object.keys(snapshots).map((id) => id.slice(0, 10)));
  const archiveRows = historyRows.map((r) => {
    if (!snapshotDays.has(r.date) || !snapshots[uid(r)]) return r;
    const snap = snapshots[uid(r)];
    return { ...r, recorded: true, p: snap.a === norm(r.a) ? snap.p : 1 - snap.p };
  });
  const upcoming = feed.filter((r) => !done(r));
  const finished = feed
    .filter(done)
    .concat(archiveRows)
    .sort((a, b) => b.date.localeCompare(a.date));
  all = upcoming.concat(finished);
  $('notice').textContent = [feedError, historyError].filter(Boolean).join(' ');
  ready = true;
  if (!$('query').value && $('date').value === today && !feed.some((r) => r.date === today))
    $('date').value = '';
  focusDay();
  chart();
  reports();
  $('refresh').disabled = false;
}
$('refresh').onclick = () => {
  const now = new Date().toLocaleDateString('sv-SE', { timeZone: 'Europe/Berlin' });
  if (now !== today) location.reload();
  else load();
};
focusDay();
load();
