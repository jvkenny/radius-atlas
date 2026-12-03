// Radius Atlas: sum a global population grid under a circle, in the browser.
const R_EARTH = 6371.0088;
const RAD = Math.PI / 180;
const R_MIN = 25, R_MAX = 2000;
const PRESETS = [25, 100, 250, 500, 1000, 2000];

const $ = (id) => document.getElementById(id);
const state = { lon: 31.2, lat: 30.0, radius: 250, pinned: false, ready: false };
// A view can be linked: ?lat=28.6&lon=77.2&r=500&zoom=3.4 opens with the circle pinned there.
const Q = new URLSearchParams(location.search);
if (Q.has('lat') && Q.has('lon') && isFinite(+Q.get('lat')) && isFinite(+Q.get('lon'))) {
  state.lat = Math.max(-89.9, Math.min(89.9, +Q.get('lat')));
  state.lon = ((+Q.get('lon') + 540) % 360) - 180;
  state.pinned = true;
}
if (+Q.get('r') > 0) state.radius = +Q.get('r');
let pop, zone, gdp, urban, gni, gini, koppen, langZone, ethZone, langZones, ethZones, countries, cities, meta, W, H, CELL;

// ---------- data ----------
async function fetchBinary(url) {
  const res = await fetch(url);
  if (!res.ok) throw new Error(`${url}: ${res.status}`);
  const buf = await res.arrayBuffer();
  const head = new Uint8Array(buf, 0, 2);
  if (head[0] !== 0x1f || head[1] !== 0x8b) return buf; // server already decoded it
  const stream = new Blob([buf]).stream().pipeThrough(new DecompressionStream('gzip'));
  return new Response(stream).arrayBuffer();
}

async function load() {
  const [m, c, ci, p, z, g] = await Promise.all([
    fetch('data/meta.json').then((r) => r.json()),
    fetch('data/countries.json').then((r) => r.json()),
    fetch('data/cities.json').then((r) => r.json()),
    fetchBinary('data/pop.f32.gz'),
    fetchBinary('data/zone.u16.gz'),
    fetchBinary('data/gdp.f32.gz').catch(() => null),
  ]);
  gdp = g ? new Float32Array(g) : null;
  const opt = (url) => fetchBinary(url).catch(() => null);
  const optJson = (url) => fetch(url).then((r) => (r.ok ? r.json() : null)).catch(() => null);
  const [u, gn, gi, ko, lz, ez, lzs, ezs, lmeta, emeta] = await Promise.all([
    opt('data/urban.u8.gz'), opt('data/gni.f32.gz'), opt('data/gini.u8.gz'), opt('data/koppen.u8.gz'),
    opt('data/lang_zone.u16.gz'), opt('data/eth_zone.u16.gz'),
    optJson('data/lang_zones.json'), optJson('data/eth_zones.json'), optJson('data/lang_meta.json'), optJson('data/eth_meta.json'),
  ]);
  Object.assign(m.sources, (await optJson('data/grids_meta.json')) || {});
  urban = u ? new Uint8Array(u) : null;
  gni = gn ? new Float32Array(gn) : null;
  gini = gi ? new Uint8Array(gi) : null;
  koppen = ko ? new Uint8Array(ko) : null;
  if (lz && lzs) { langZone = new Uint16Array(lz); langZones = lzs; acc.lang = new Float64Array(lzs.length); if (lmeta) m.sources.language = lmeta.source; }
  if (ez && ezs) { ethZone = new Uint16Array(ez); ethZones = ezs; acc.eth = new Float64Array(ezs.length); if (emeta) m.sources.ethnicity = emeta.source; }
  meta = m; countries = c; cities = ci;
  W = m.width; H = m.height; CELL = m.cell_deg;
  pop = new Float32Array(p); zone = new Uint16Array(z);
  cellArea = new Float64Array(H);
  for (let r = 0; r < H; r++) {
    const top = (90 - r * CELL) * RAD, bot = (90 - (r + 1) * CELL) * RAD;
    cellArea[r] = R_EARTH ** 2 * (CELL * RAD) * (Math.sin(top) - Math.sin(bot));
  }
  $('sources').innerHTML = Object.values(m.sources).map((s) => `<li>${esc(s)}</li>`).join('');
  state.ready = true;
}

const acc = { lang: null, eth: null };

// ---------- geometry ----------
function haversine(lon1, lat1, lon2, lat2) {
  const dLat = (lat2 - lat1) * RAD, dLon = (lon2 - lon1) * RAD;
  const a = Math.sin(dLat / 2) ** 2 + Math.cos(lat1 * RAD) * Math.cos(lat2 * RAD) * Math.sin(dLon / 2) ** 2;
  return 2 * R_EARTH * Math.asin(Math.min(1, Math.sqrt(a)));
}

function circlePolygon(lon, lat, radiusKm, n = 180) {
  const d = radiusKm / R_EARTH, lat1 = lat * RAD, ring = [];
  for (let i = 0; i <= n; i++) {
    const b = (i / n) * 2 * Math.PI;
    const lat2 = Math.asin(Math.sin(lat1) * Math.cos(d) + Math.cos(lat1) * Math.sin(d) * Math.cos(b));
    const dLon = Math.atan2(Math.sin(b) * Math.sin(d) * Math.cos(lat1), Math.cos(d) - Math.sin(lat1) * Math.sin(lat2));
    ring.push([lon + dLon / RAD, lat2 / RAD]); // longitudes stay continuous around the centre
  }
  return { type: 'Feature', geometry: { type: 'Polygon', coordinates: [ring] }, properties: {} };
}

// Sum population per country for every grid cell whose centre is inside the circle.
function sumCircle(lon, lat, radiusKm) {
  const byZone = new Float64Array(countries.length);
  const d = radiusKm / R_EARTH, lat1 = lat * RAD;
  const sin1 = Math.sin(lat1), cos1 = Math.cos(lat1), cosD = Math.cos(d);
  const dLatDeg = d / RAD;
  const r0 = Math.max(0, Math.floor((90 - (lat + dLatDeg)) / CELL));
  const r1 = Math.min(H - 1, Math.ceil((90 - (lat - dLatDeg)) / CELL));
  let total = 0, gdpSum = 0, gdpPop = 0, gniSum = 0, gniPop = 0, giniSum = 0, giniPop = 0, city = 0, town = 0;
  const N = W * H, climate = new Float64Array(6), ethFallback = ethZone ? new Float64Array(countries.length) : null;
  if (acc.lang) acc.lang.fill(0);
  if (acc.eth) acc.eth.fill(0);
  for (let r = r0; r <= r1; r++) {
    const phi = (90 - (r + 0.5) * CELL) * RAD;
    const x = (cosD - sin1 * Math.sin(phi)) / (cos1 * Math.cos(phi));
    if (x > 1) continue;
    const half = x < -1 ? 180 : Math.acos(x) / RAD;
    let c0 = Math.ceil((lon - half + 180) / CELL - 0.5);
    let c1 = Math.floor((lon + half + 180) / CELL - 0.5);
    if (c1 - c0 + 1 > W) { c0 = 0; c1 = W - 1; }
    const base = r * W;
    for (let c = c0; c <= c1; c++) {
      const i = base + (((c % W) + W) % W);
      const p = pop[i];
      if (p > 0) {
        byZone[zone[i]] += p; total += p;
        if (gdp && gdp[i] > 0) { gdpSum += gdp[i]; gdpPop += p; }
        if (gni && gni[i] > 0) { gniSum += gni[i]; gniPop += p; }
        if (gini && gini[i] > 0) { giniSum += gini[i] * p; giniPop += p; }
        if (urban) { city += (p * urban[i]) / 255; town += (p * urban[N + i]) / 255; }
        if (koppen) climate[KOPPEN_GROUP[koppen[i]]] += p;
        if (langZone) acc.lang[langZone[i]] += p;
        if (ethZone) { const e = ethZone[i]; if (e) acc.eth[e] += p; else ethFallback[zone[i]] += p; }
      }
    }
  }
  return { byZone, total, gdpSum, gdpPop, gniSum, gniPop, giniSum, giniPop, city, town, climate, ethFallback };
}

// ---------- aggregation ----------
const KOPPEN_GROUP = new Uint8Array(256);
for (let k = 1; k <= 30; k++) KOPPEN_GROUP[k] = k <= 3 ? 1 : k <= 7 ? 2 : k <= 16 ? 3 : k <= 28 ? 4 : 5;
const KOPPEN_NAMES = ['', 'Tropical', 'Arid', 'Temperate', 'Continental', 'Polar'];

const STATS = [
  ['gdp', 'Economic output per person', (v) => '$' + (Math.round(v / 100) * 100).toLocaleString('en-US'), 'GDP, PPP · local'],
  ['gni', 'Income per person', (v) => '$' + (Math.round(v / 100) * 100).toLocaleString('en-US'), 'GNI, PPP · local'],
  ['gini', 'Income inequality', (v) => v.toFixed(2), 'Gini, avg of regions · local'],
  ['hdi', 'Human Development Index', (v) => v.toFixed(3), (v) => (v >= 0.8 ? 'very high' : v >= 0.7 ? 'high' : v >= 0.55 ? 'medium' : 'low')],
  ['le', 'Life expectancy', (v) => v.toFixed(1), 'years'],
  ['age', 'Median age', (v) => v.toFixed(1), 'years'],
  ['mys', 'Schooling, adults', (v) => v.toFixed(1), 'years'],
  ['lit', 'Adult literacy', (v) => v.toFixed(0) + '%', ''],
  ['tfr', 'Births per woman', (v) => v.toFixed(2), ''],
  ['imr', 'Infant mortality', (v) => v.toFixed(1), 'per 1,000 births'],
  ['gii', 'Gender Inequality Index', (v) => v.toFixed(3), '0 = equal'],
  ['young', 'Under 15', (v) => v.toFixed(0) + '%', ''],
  ['old', '65 and over', (v) => v.toFixed(0) + '%', ''],
  ['sexr', 'Men per 100 women', (v) => (v * 100).toFixed(0), ''],
  ['elec', 'Have electricity', (v) => v.toFixed(0) + '%', ''],
  ['net', 'Use the internet', (v) => v.toFixed(0) + '%', ''],
  ['water', 'Improved drinking water', (v) => v.toFixed(0) + '%', ''],
];

function aggregate(sum) {
  const { byZone, total, gdpSum, gdpPop } = sum;
  const present = [];
  for (let i = 1; i < byZone.length; i++) if (byZone[i] > 0 && countries[i]) present.push([countries[i], byZone[i]]);
  present.sort((a, b) => b[1] - a[1]);

  const means = {};
  for (const [key] of STATS) {
    if (key === 'gdp' || (key === 'gni' && gni) || key === 'gini') continue;
    let num = 0, den = 0;
    for (const [c, p] of present) if (c[key] != null) { num += c[key] * p; den += p; }
    means[key] = den > 0 && den / total >= 0.5 ? { value: num / den, coverage: den / total } : null;
  }

  means.gdp = gdpPop > 0 && gdpPop / total >= 0.5 ? { value: gdpSum / gdpPop, coverage: gdpPop / total } : null;

  const ratio = (num, den) => (den > 0 && den / total >= 0.5 ? { value: num / den, coverage: den / total } : null);
  if (gni) means.gni = ratio(sum.gniSum, sum.gniPop);
  means.gini = gini ? ratio(sum.giniSum / 200, sum.giniPop) : null;

  // Each composition is built from zones: local zones where a source maps groups inside countries, else whole countries.
  const mix = {};
  for (const dim of ['lang', 'rel', 'eth']) {
    const out = new Map();
    let estimated = 0, local = 0;
    const add = (d, p) => {
      if (!d || !d.items.length) { out.set('No data', (out.get('No data') || 0) + p); return; }
      if (d.approx) estimated += p;
      if (d.local) local += p;
      for (const [label, share] of d.items) out.set(label, (out.get(label) || 0) + share * p);
    };
    const zones = dim === 'lang' ? langZones : dim === 'eth' ? ethZones : null;
    if (zones) {
      const a = acc[dim];
      for (let z = 1; z < a.length; z++) if (a[z] > 0) add(zones[z], a[z]);
      if (dim === 'lang' && a[0] > 0) add(null, a[0]);
      if (dim === 'eth') for (let z = 1; z < sum.ethFallback.length; z++) if (sum.ethFallback[z] > 0) add(countries[z] && countries[z].eth, sum.ethFallback[z]);
    } else {
      for (const [c, p] of present) add(c[dim], p);
    }
    mix[dim] = { rows: [...out.entries()].map(([k, v]) => [k, v / total]), estimated: estimated / total, local: local / total };
  }
  const settle = urban ? [['Cities', sum.city / total], ['Towns and suburbs', sum.town / total], ['Rural areas', Math.max(0, 1 - (sum.city + sum.town) / total)]] : null;
  const climate = koppen ? KOPPEN_NAMES.map((n, k) => [n, sum.climate[k] / total]).filter((r, k) => k > 0 && r[1] > 0.001) : null;
  return { present, means, mix, total, settle, climate };
}

// ---------- rendering ----------
const esc = (s) => String(s).replace(/[&<>"]/g, (ch) => ({ '&': '&amp;', '<': '&lt;', '>': '&gt;', '"': '&quot;' }[ch]));

function fmtPop(n) {
  if (n >= 1e9) return (n / 1e9).toFixed(2) + ' billion';
  if (n >= 1e6) return (n / 1e6).toFixed(n >= 1e8 ? 0 : 1) + ' million';
  if (n >= 1e4) return Math.round(n / 1e3).toLocaleString('en-US') + ',000';
  return Math.round(n / 100) * 100 > 0 ? (Math.round(n / 100) * 100).toLocaleString('en-US') : n >= 1 ? 'under 100' : '0';
}
const fmtShort = (n) => (n >= 1e9 ? (n / 1e9).toFixed(2) + ' B' : n >= 1e6 ? (n / 1e6).toFixed(1) + ' M' : n >= 1e3 ? Math.round(n / 1e3) + ' K' : String(Math.round(n)));
const fmtPct = (f) => (f >= 0.995 ? '100%' : f >= 0.1 ? Math.round(f * 100) + '%' : f >= 0.001 ? (f * 100).toFixed(1) + '%' : '<0.1%');

const REST = new Set(['Other / unspecified', 'No data']);
function bars(el, rows, limit = 5, valueFmt = fmtPct) {
  const named = rows.filter(([k]) => !REST.has(k)).sort((a, b) => b[1] - a[1]);
  const shown = named.slice(0, limit);
  let rest = named.slice(limit).reduce((s, r) => s + r[1], 0);
  for (const [k, v] of rows) if (k === 'Other / unspecified') rest += v;
  const noData = rows.find(([k]) => k === 'No data');
  const out = shown.map(([k, v]) => row(k, v, valueFmt, ''));
  if (rest > 0.0005) out.push(row(named.length > limit ? `Other (${named.length - limit} more named)` : 'Other / unspecified', rest, valueFmt, 'rest'));
  if (noData && noData[1] > 0.0005) out.push(row('No data', noData[1], valueFmt, 'rest'));
  el.innerHTML = out.join('');
}
function row(name, frac, valueFmt, cls) {
  return `<div class="bar ${cls}"><span class="name" title="${esc(name)}">${esc(name)}</span><span class="pct">${valueFmt(frac)}</span>` +
    `<div class="track"><div class="fill" style="width:${Math.max(0.5, Math.min(100, frac * 100)).toFixed(1)}%"></div></div></div>`;
}
function note(el, text) {
  el.insertAdjacentHTML('beforeend', `<p class="note">${esc(text)}</p>`);
}

function nearestCity(lon, lat) {
  let best = null, bestD = Infinity;
  for (const c of cities) {
    if (Math.abs(c[2] - lat) > 3) continue;
    const d = haversine(lon, lat, c[1], c[2]);
    if (d < bestD) { bestD = d; best = c; }
  }
  return best && bestD < 150 ? { city: best, km: bestD } : null;
}

function render() {
  if (!state.ready) return;
  const { lon, lat, radius } = state;
  const agg = aggregate(sumCircle(lon, lat, radius));
  const areaKm2 = 2 * Math.PI * R_EARTH ** 2 * (1 - Math.cos(radius / R_EARTH));

  const near = nearestCity(lon, lat);
  const top = agg.present[0];
  const place = near ? (near.km < Math.max(15, radius * 0.15) ? near.city[0] : `near ${near.city[0]}`) : top ? top[0].name : 'open ocean';
  $('where').textContent = `Within ${radius.toLocaleString('en-US')} km of ${place}`;
  $('coords').textContent = `${Math.abs(lat).toFixed(2)}°${lat >= 0 ? 'N' : 'S'}, ${Math.abs(lon).toFixed(2)}°${lon >= 0 ? 'E' : 'W'} · ${Math.round(areaKm2).toLocaleString('en-US')} km²`;

  $('pop').textContent = fmtPop(agg.total);
  const share = agg.total / meta.world_pop;
  $('pop-sub').textContent = agg.total < 1
    ? 'No one lives inside this circle.'
    : `people · ${fmtPct(share)} of the world · ${(agg.total / areaKm2).toFixed(agg.total / areaKm2 < 10 ? 1 : 0)} per km²`;

  $('body').hidden = agg.total < 1;
  if (agg.total < 1) return;

  $('n-countries').textContent = agg.present.length === 1 ? '1 country' : `${agg.present.length} countries and territories`;
  bars($('bars-countries'), agg.present.map(([c, p]) => [c.name, p / agg.total]), 5);

  for (const [dim, label] of [['lang', 'language'], ['rel', 'religion'], ['eth', 'ethnic group']]) {
    const el = $('bars-' + dim);
    bars(el, agg.mix[dim].rows, 5);
    const tag = $('tag-' + dim);
    if (tag) tag.textContent = agg.mix[dim].local > 0.005 ? `modelled from mapped group areas for ${fmtPct(agg.mix[dim].local)} of these people` : 'national figures';
    if (agg.mix[dim].estimated > 0.05) {
      note(el, `${fmtPct(agg.mix[dim].estimated)} of these people live in countries where the source names the main ${label} but gives no percentages; they are counted under it.`);
    }
  }

  for (const [id, rows] of [['settle', agg.settle], ['climate', agg.climate]]) {
    $('sec-' + id).hidden = !rows;
    if (rows) bars($('bars-' + id), rows, 5);
  }

  $('stats').innerHTML = STATS.map(([key, title, fmt, unit]) => {
    const m = agg.means[key];
    if (!m) return `<div><dt>${title}</dt><dd>–</dd></div>`;
    const u = typeof unit === 'function' ? unit(m.value) : unit;
    return `<div><dt>${title}</dt><dd>${fmt(m.value)}${u ? `<small>${u}</small>` : ''}</dd></div>`;
  }).join('');

  const inside = cities.filter((c) => Math.abs(c[2] - lat) * 111.2 <= radius && haversine(lon, lat, c[1], c[2]) <= radius).slice(0, 6);
  $('cities').innerHTML = inside.length
    ? inside.map((c) => `<li><span>${esc(c[0])}</span><span>${fmtShort(c[3])}</span></li>`).join('')
    : '<li><span class="muted">No city over 100,000 inside the circle.</span></li>';
}

// ---------- map ----------
// Haust Canvas (our own style, fonts and sprites) over a planet-wide OpenMapTiles-schema tileset.
// Our own Haust tiles on nova cover North America only, so the tiles come from OpenFreeMap.
const BASEMAP = new URLSearchParams(location.search).get('basemap') || 'canvas';
async function haustStyle(name) {
  const base = new URL('basemap', location.href).href.replace(/\/$/, '');
  const text = await fetch(`basemap/styles/haust-${name}.json`).then((r) => r.text());
  const style = JSON.parse(text.replaceAll('{base}', base));
  style.sources.osm = {
    type: 'vector',
    url: 'https://tiles.openfreemap.org/planet',
    attribution: '© <a href="https://www.openstreetmap.org/copyright">OpenStreetMap</a> · <a href="https://openmaptiles.org/">OpenMapTiles</a> · <a href="https://openfreemap.org/">OpenFreeMap</a>',
  };
  style.projection = { type: 'globe' };
  style.sky = { 'atmosphere-blend': 0 };
  return style;
}

const dataReady = load();
const map = new maplibregl.Map({
  container: 'map',
  center: [state.lon, state.lat],
  zoom: +Q.get('zoom') > 0 ? +Q.get('zoom') : 3.2,
  minZoom: 1,
  maxZoom: 11,
  attributionControl: { compact: true },
  style: await haustStyle(BASEMAP),
});
map.on('load', () => {
  map.addSource('circle', { type: 'geojson', data: circlePolygon(state.lon, state.lat, state.radius) });
  map.addLayer({ id: 'circle-fill', type: 'fill', source: 'circle', paint: { 'fill-color': '#1F1D18', 'fill-opacity': 0.07 } }, 'haust-below-roads');
  map.addLayer({ id: 'circle-halo', type: 'line', source: 'circle', paint: { 'line-color': '#F6F8FA', 'line-width': 4.5, 'line-opacity': 0.85 } }, 'haust-below-labels');
  mapReady = true;
  map.addLayer({ id: 'circle-line', type: 'line', source: 'circle', paint: { 'line-color': '#1F1D18', 'line-width': 2, 'line-dasharray': state.pinned ? [1, 0] : [2, 1.5] } }, 'haust-below-labels');
});
map.addControl(new maplibregl.NavigationControl({ showCompass: false }), 'top-left');
map.dragRotate.disable();
map.touchZoomRotate.disableRotation();


// ---------- map overlays ----------
// The grid is equirectangular; it is resampled into a Web Mercator canvas so it sits correctly on the map.
const RAMP = {
  rowan: ['#FAEBDD', '#EEBE94', '#D98A4E', '#B95A1F', '#7E3A16', '#45200D'],
  glacial: ['#EEF6F7', '#BCDDE0', '#7BBAC0', '#4196A0', '#2F6B73', '#1C3F44'],
  fissure: ['#C3D1DE', '#8DA3BC', '#5F738D', '#405664', '#24323D'],
  birch: ['#F6EDD3', '#E9CB80', '#CC9C2E', '#9C7128', '#6A4B1F', '#3A2914'],
  moss: ['#EFEFD6', '#CDD08A', '#9EA43C', '#767D1F', '#4D5A1F', '#2B3414'],
};
const RELIGION_COLORS = {
  Christian: '#5F738D', Muslim: '#767D1F', Hindu: '#B95A1F', Buddhist: '#CC9C2E', Jewish: '#2F6B73',
  'Folk / traditional': '#9A7A6E', Unaffiliated: '#A3CAEA', Sikh: '#9C4D4F', 'Other / unspecified': '#AEC0D1',
};
const national = (key) => (i) => { const c = countries[zone[i]]; return c && c[key] != null ? c[key] : NaN; };
const OVERLAYS = {
  none: { label: 'Basemap only' },
  density: {
    label: 'Population density', note: 'People per km², on the 9 km grid.', colors: RAMP.rowan,
    breaks: [10, 50, 200, 1000, 5000], ticks: ['1', '10', '50', '200', '1,000', '5,000+'],
    value: (i, row) => (pop[i] / cellArea[row] >= 1 ? pop[i] / cellArea[row] : NaN),
  },
  gdp: {
    label: 'Economic output per person', note: 'GDP per person (PPP), district-level estimates, shown where people live.', colors: RAMP.glacial,
    breaks: [3000, 8000, 20000, 40000, 80000], ticks: ['<$3k', '$3k', '$8k', '$20k', '$40k', '$80k+'],
    value: (i) => (pop[i] >= 1 && gdp && gdp[i] > 0 ? gdp[i] / pop[i] : NaN),
  },
  hdi: {
    label: 'Human Development Index', note: 'National values. Classes are the UN tiers: low, medium, high, very high.', colors: RAMP.fissure,
    breaks: [0.55, 0.7, 0.8, 0.9], ticks: ['<0.55', '0.55', '0.70', '0.80', '0.90+'], value: null, key: 'hdi',
  },
  age: {
    label: 'Median age', note: 'National values, in years.', colors: RAMP.moss,
    breaks: [20, 25, 30, 35, 40], ticks: ['<20', '20', '25', '30', '35', '40+'], value: null, key: 'age',
  },
  tfr: {
    label: 'Births per woman', note: 'National values.', colors: RAMP.birch,
    breaks: [1.5, 2.1, 3, 4, 5], ticks: ['<1.5', '1.5', '2.1', '3', '4', '5+'], value: null, key: 'tfr',
  },
  gini: {
    label: 'Income inequality', note: 'Gini of disposable income by region; higher is more unequal.', colors: RAMP.rowan.slice(0, 5),
    breaks: [0.3, 0.35, 0.4, 0.5], ticks: ['<0.30', '0.30', '0.35', '0.40', '0.50+'],
    value: (i) => (gini && gini[i] > 0 ? gini[i] / 200 : NaN), needs: () => gini,
  },
  city: {
    label: 'Share living in cities', note: 'Share of each cell\'s people in an urban centre, where people live.', colors: RAMP.fissure,
    breaks: [0.05, 0.25, 0.5, 0.75], ticks: ['<5%', '5%', '25%', '50%', '75%+'],
    value: (i) => (urban && pop[i] >= 1 ? urban[i] / 255 : NaN), needs: () => urban,
  },
  climate: {
    label: 'Climate', note: 'Köppen-Geiger main groups, 1991–2020.',
    categories: { Tropical: '#3C4A1C', Arid: '#CC9C2E', Temperate: '#8C8A4E', Continental: '#5F738D', Polar: '#CCDBE1' },
    cell: (i) => KOPPEN_NAMES[KOPPEN_GROUP[koppen ? koppen[i] : 0]], needs: () => koppen,
  },
  religion: {
    label: 'Largest religion', note: 'The largest group in each country, national figures.', categories: RELIGION_COLORS,
    category: (i) => { const c = countries[zone[i]]; return c && c.rel ? c.rel.items[0][0] : null; },
  },
};
let cellArea, mapReady = false, overlayName = new URLSearchParams(location.search).get('layer') || 'density';
if (!OVERLAYS[overlayName]) overlayName = 'density';

const hexRgb = (h) => [parseInt(h.slice(1, 3), 16), parseInt(h.slice(3, 5), 16), parseInt(h.slice(5, 7), 16)];
const pack = (h) => { const [r, g, b] = hexRgb(h); return ((255 << 24) | (b << 16) | (g << 8) | r) >>> 0; };

// Each overlay becomes a per-cell colour function, then raster tiles are drawn from the grid on demand.
const painters = {};
function painter(name) {
  if (painters[name]) return painters[name];
  const def = OVERLAYS[name];
  const colors = def.colors ? def.colors.map(pack) : null;
  const classify = (v) => { let k = 0; while (k < def.breaks.length && v >= def.breaks[k]) k++; return colors[k]; };
  let fn;
  if (def.cell) {
    const cat = Object.fromEntries(Object.entries(def.categories).map(([k, v]) => [k, pack(v)]));
    fn = (i) => cat[def.cell(i)] || 0;
  } else if (def.key || def.categories) {
    const zoneColor = new Uint32Array(countries.length);
    for (let z = 1; z < countries.length; z++) {
      const c = countries[z];
      if (!c) continue;
      if (def.categories) { const k = c.rel ? c.rel.items[0][0] : null; zoneColor[z] = k && def.categories[k] ? pack(def.categories[k]) : 0; }
      else if (c[def.key] != null) zoneColor[z] = classify(c[def.key]);
    }
    fn = (i) => zoneColor[zone[i]];
  } else {
    fn = (i, row) => { const v = def.value(i, row); return v === v ? classify(v) : 0; };
  }
  return (painters[name] = fn);
}

const TILE = 256;
function drawTile(name, z, x, y) {
  const paint = painter(name), n = 2 ** z;
  const canvas = new OffscreenCanvas(TILE, TILE), ctx = canvas.getContext('2d');
  const img = ctx.createImageData(TILE, TILE), px = new Uint32Array(img.data.buffer);
  const cols = new Int32Array(TILE);
  for (let i = 0; i < TILE; i++) cols[i] = Math.min(W - 1, Math.floor(((x + (i + 0.5) / TILE) / n) * W));
  for (let j = 0; j < TILE; j++) {
    const lat = Math.atan(Math.sinh(Math.PI * (1 - (2 * (y + (j + 0.5) / TILE)) / n))) / RAD;
    const row = Math.min(H - 1, Math.max(0, Math.floor((90 - lat) / CELL)));
    const base = row * W, out = j * TILE;
    for (let i = 0; i < TILE; i++) px[out + i] = paint(base + cols[i], row);
  }
  ctx.putImageData(img, 0, 0);
  return canvas.convertToBlob({ type: 'image/png' }).then((b) => b.arrayBuffer());
}
maplibregl.addProtocol('atlas', async (params) => {
  const [, name, z, x, y] = params.url.match(/^atlas:\/\/(\w+)\/(\d+)\/(\d+)\/(\d+)/);
  await dataReady;
  return { data: await drawTile(name, +z, +x, +y) };
});

function legend(def) {
  const el = $('legend');
  if (!def.colors && !def.categories) { el.innerHTML = ''; return; }
  const body = def.colors
    ? `<div class="ramp">${def.colors.map((c) => `<i style="background:${c}"></i>`).join('')}</div><div class="ticks">${def.ticks.map((t) => `<span>${t}</span>`).join('')}</div>`
    : `<div class="cats">${Object.entries(def.categories).map(([k, c]) => `<span><i style="background:${c}"></i>${esc(k)}</span>`).join('')}</div>`;
  el.innerHTML = body + `<p>${esc(def.note)}</p>`;
}

function applyOverlay() {
  const def = OVERLAYS[overlayName];
  legend(def);
  if (!mapReady) return;
  if (map.getLayer('overlay')) map.removeLayer('overlay');
  if (map.getSource('overlay')) map.removeSource('overlay');
  if (!def.colors && !def.categories) return;
  map.addSource('overlay', { type: 'raster', tiles: [`atlas://${overlayName}/{z}/{x}/{y}`], tileSize: TILE, minzoom: 0, maxzoom: 7 });
  map.addLayer({
    id: 'overlay', type: 'raster', source: 'overlay',
    paint: { 'raster-opacity': 0.82, 'raster-resampling': 'nearest', 'raster-fade-duration': 0 },
  }, 'circle-fill');
}
dataReady.then(() => {
  for (const o of $('overlay').options) o.hidden = !!(OVERLAYS[o.value].needs && !OVERLAYS[o.value].needs());
});
$('overlay').innerHTML = Object.entries(OVERLAYS).map(([k, d]) => `<option value="${k}">${d.label}</option>`).join('');
$('overlay').value = overlayName;
$('overlay').addEventListener('change', (e) => { overlayName = e.target.value; applyOverlay(); });
map.on('load', applyOverlay);

let queued = false;
function update() {
  if (queued) return;
  queued = true;
  requestAnimationFrame(() => {
    queued = false;
    const src = map.getSource('circle');
    if (src) src.setData(circlePolygon(state.lon, state.lat, state.radius));
    render();
  });
}
function moveTo(lngLat) {
  state.lon = ((lngLat.lng + 540) % 360) - 180;
  state.lat = Math.max(-89.9, Math.min(89.9, lngLat.lat));
  update();
}
map.on('mousemove', (e) => { if (!state.pinned) moveTo(e.lngLat); });
map.on('click', (e) => {
  const coarse = matchMedia('(pointer: coarse)').matches;
  if (coarse) { state.pinned = true; moveTo(e.lngLat); return; }
  state.pinned = !state.pinned;
  moveTo(e.lngLat);
  $('hint').textContent = state.pinned
    ? 'Circle pinned. Click the map to release it.'
    : 'Move the pointer to explore. Click to pin the circle; click again to release.';
  if (map.getLayer('circle-line')) map.setPaintProperty('circle-line', 'line-dasharray', state.pinned ? [1, 0] : [2, 1.5]);
});

// ---------- radius control (log scale) ----------
const slider = $('radius');
const toRadius = (t) => R_MIN * (R_MAX / R_MIN) ** (t / 1000);
const toSlider = (r) => Math.round(1000 * Math.log(r / R_MIN) / Math.log(R_MAX / R_MIN));
const snap = (r) => (r < 100 ? Math.round(r / 5) * 5 : r < 500 ? Math.round(r / 10) * 10 : Math.round(r / 50) * 50);
function setRadius(r, fromSlider = false) {
  state.radius = Math.max(R_MIN, Math.min(R_MAX, snap(r)));
  if (!fromSlider) slider.value = toSlider(state.radius);
  $('radius-out').textContent = state.radius.toLocaleString('en-US') + ' km';
  for (const b of $('chips').children) b.setAttribute('aria-pressed', String(+b.dataset.r === state.radius));
  update();
}
$('chips').innerHTML = PRESETS.map((r) => `<button type="button" data-r="${r}">${r.toLocaleString('en-US')}</button>`).join('');
$('chips').addEventListener('click', (e) => { if (e.target.dataset.r) setRadius(+e.target.dataset.r); });
slider.addEventListener('input', () => setRadius(toRadius(+slider.value), true));
if (matchMedia('(pointer: coarse)').matches) $('hint').textContent = 'Tap the map to move the circle.';
else if (state.pinned) $('hint').textContent = 'Circle pinned. Click the map to release it.';

setRadius(state.radius);
dataReady.then(update).catch((err) => {
  $('where').textContent = 'The data did not load.';
  $('coords').textContent = String(err.message || err);
});

window.__atlas = { state, sumCircle: (...a) => sumCircle(...a), aggregate, setRadius, moveTo, map };
