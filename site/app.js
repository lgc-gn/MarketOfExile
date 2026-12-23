// MarketOfExile price page. Plain JS, no build step: reads data/index.json and data/<league>.json.
"use strict";

const state = {
  index: null,
  data: null,        // current league file
  unit: "auto",
  category: "",
  search: "",
  showThin: false,
  sort: { key: "volume_24h", asc: false },
  selected: null,    // item id with the chart open
};

const $ = (id) => document.getElementById(id);
const DIVINE_ID = "Metadata/Items/Currency/CurrencyModValues";
const UNIT_LABEL = { ex: "ex", div: "div", chaos: "c" };
const CLASS_LABEL = {
  StackableCurrency: "Currency",
  DelveStackableSocketableCurrency: "Socketable",
  MapFragment: "Fragment",
  SoulCore: "Soul Core",
};

// ---------- formatting ----------

function fmtNum(v) {
  if (v == null || !isFinite(v)) return "–";
  const a = Math.abs(v);
  if (a >= 10000) return Math.round(v).toLocaleString();
  if (a >= 100) return v.toFixed(0);
  if (a >= 10) return v.toFixed(1);
  if (a >= 1) return v.toFixed(2);
  if (a >= 0.01) return v.toFixed(3);
  return v.toPrecision(2);
}

function fmtPct(v) {
  if (v == null) return { text: "–", cls: "na" };
  if (Math.abs(v) < 0.5) return { text: `${v >= 0 ? "+" : ""}${v.toFixed(1)}%`, cls: "flat" };
  return v > 0 ? { text: `▲ ${v.toFixed(1)}%`, cls: "up" } : { text: `▼ ${Math.abs(v).toFixed(1)}%`, cls: "down" };
}

// Forecast % change: signed, no arrows (so it doesn't read like an observed move).
function fmtFc(v) {
  if (v == null) return { text: "–", cls: "fc na" };
  const text = `${v >= 0 ? "+" : "−"}${Math.abs(v).toFixed(1)}%`;
  return { text, cls: `fc ${Math.abs(v) < 0.5 ? "flat" : v > 0 ? "up" : "down"}` };
}

const FC_H = [1, 3, 6];
const hasFc = (it) => FC_H.some((h) => it[`fc_${h}h`] != null);

function fmtTime(iso, withDate = true) {
  const d = new Date(iso);
  const opts = withDate
    ? { month: "short", day: "numeric", hour: "numeric", minute: "2-digit" }
    : { hour: "numeric", minute: "2-digit" };
  return d.toLocaleString(undefined, opts);
}

function prettyClass(c) { return CLASS_LABEL[c] || c.replace(/([a-z])([A-Z])/g, "$1 $2") || "Other"; }

// ---------- unit conversion ----------

// Latest non-null value of a series at or before index i.
function lastAt(series, i) {
  for (let k = Math.min(i, series.length - 1); k >= 0; k--) if (series[k] != null) return series[k];
  return null;
}

function latestRate(unit) {
  const d = state.data, n = d.hours.length - 1;
  if (unit === "div") return lastAt(d.divine, n);
  if (unit === "chaos") return lastAt(d.chaos, n);
  return 1;
}

// Unit to show for an item price (in Exalted). Auto: Divine when worth at least 1 Divine.
function pickUnit(priceEx, id) {
  if (state.unit !== "auto") return state.unit;
  if (id === DIVINE_ID) return "ex";  // Divine in Divine is always 1
  const div = latestRate("div");
  return div && priceEx >= div ? "div" : "ex";
}

function convert(priceEx, unit) {
  const r = latestRate(unit);
  return r ? priceEx / r : null;
}

// Hourly series in one unit, using each hour's own Divine/Chaos rate (carried forward if missing).
function seriesIn(history, unit) {
  const d = state.data;
  if (unit === "ex") return history.slice();
  const ref = unit === "div" ? d.divine : d.chaos;
  let carry = null;
  return history.map((v, i) => {
    if (ref[i] != null) carry = ref[i];
    return v != null && carry ? v / carry : null;
  });
}

// ---------- loading ----------

async function getJSON(path) {
  const r = await fetch(path, { cache: "no-store" });
  if (!r.ok) throw new Error(`${path}: HTTP ${r.status}`);
  return r.json();
}

async function loadLeague(slug) {
  const entry = state.index.leagues.find((l) => l.slug === slug) || state.index.leagues[0];
  state.data = await getJSON(`data/${entry.file}`);
  state.selected = null;
  $("detail").hidden = true;
  const cats = [...new Set(state.data.items.map((i) => i.class))].sort();
  const sel = $("category");
  sel.replaceChildren(new Option("All", ""), ...cats.map((c) => new Option(prettyClass(c), c)));
  sel.value = cats.includes(state.category) ? state.category : "";
  state.category = sel.value;
  $("updated").textContent = `Last hour: ${fmtTime(state.data.last_hour)} · exported ${fmtTime(state.index.generated_at)}`;
  const fc = !!state.data.forecast;
  $("table").classList.toggle("no-fc", !fc);
  $("fcNote").hidden = !fc;
  if (!fc && state.sort.key.startsWith("fc_")) state.sort = { key: "volume_24h", asc: false };
  render();
}

async function init() {
  try {
    state.index = await getJSON("data/index.json");
  } catch (e) {
    $("rows").innerHTML = "";
    $("empty").hidden = false;
    $("empty").textContent = "No data yet. Run: python -m marketofexile.prices solve, then python -m marketofexile.serve";
    return;
  }
  const params = new URLSearchParams(location.hash.slice(1));
  const leagueSel = $("league");
  leagueSel.replaceChildren(...state.index.leagues.map((l) => new Option(`${l.name} (${l.n_items})`, l.slug)));
  if (params.get("league")) leagueSel.value = params.get("league");
  leagueSel.addEventListener("change", () => { saveHash(); loadLeague(leagueSel.value); });
  $("unit").addEventListener("change", (e) => { state.unit = e.target.value; render(); if (state.selected) openDetail(state.selected); });
  $("category").addEventListener("change", (e) => { state.category = e.target.value; render(); });
  $("search").addEventListener("input", (e) => { state.search = e.target.value.trim().toLowerCase(); render(); });
  $("showThin").addEventListener("change", (e) => { state.showThin = e.target.checked; render(); });
  $("detailClose").addEventListener("click", closeDetail);
  document.querySelectorAll("th[data-sort]").forEach((th) => th.addEventListener("click", () => {
    const key = th.dataset.sort;
    state.sort = state.sort.key === key ? { key, asc: !state.sort.asc } : { key, asc: key === "name" };
    render();
  }));
  window.addEventListener("resize", () => { if (state.selected) drawChart(); });
  await loadLeague(leagueSel.value);
}

function saveHash() {
  history.replaceState(null, "", `#league=${encodeURIComponent($("league").value)}`);
}

// ---------- tiles ----------

function renderTiles() {
  const d = state.data, n = d.hours.length - 1;
  const div = lastAt(d.divine, n), chaos = lastAt(d.chaos, n);
  const divItem = d.items.find((i) => i.name === "Divine Orb");
  const chaosItem = d.items.find((i) => i.name === "Chaos Orb");
  const tiles = [
    { label: "Divine Orb", value: div ? `${fmtNum(div)} ex` : "–", delta: divItem && divItem.chg_24h },
    { label: "Chaos Orb", value: chaos ? `${fmtNum(chaos)} ex` : "–", delta: chaosItem && chaosItem.chg_24h },
    { label: "Chaos per Divine", value: div && chaos ? `${fmtNum(div / chaos)} c` : "–" },
    { label: "Items priced (last 24h)", value: String(d.items.length) },
  ];
  $("tiles").replaceChildren(...tiles.map((t) => {
    const el = document.createElement("div");
    el.className = "tile";
    const lab = document.createElement("div"); lab.className = "label"; lab.textContent = t.label;
    const val = document.createElement("div"); val.className = "value"; val.textContent = t.value;
    el.append(lab, val);
    if (t.delta !== undefined) {
      const p = fmtPct(t.delta);
      const del = document.createElement("div"); del.className = `delta ${p.cls}`; del.textContent = `${p.text} in 24h`;
      el.append(del);
    }
    return el;
  }));
}

// ---------- table ----------

function sparkPath(values, w, h) {
  const pts = values.map((v, i) => [i, v]).filter(([, v]) => v != null);
  if (pts.length < 2) return "";
  const logs = pts.map(([, v]) => Math.log(v));
  const lo = Math.min(...logs), hi = Math.max(...logs);
  const span = hi - lo || 1;
  const n = values.length - 1 || 1;
  let d = "", prev = -2;
  pts.forEach(([i], k) => {
    const x = (i / n) * w, y = h - 2 - ((logs[k] - lo) / span) * (h - 4);
    d += `${i === prev + 1 ? "L" : "M"}${x.toFixed(1)},${y.toFixed(1)}`;
    prev = i;
  });
  return d;
}

function visibleItems() {
  const { search, category, showThin, sort } = state;
  let items = state.data.items.filter((i) =>
    (showThin || !i.thin || i.id === state.selected) &&
    (!category || i.class === category) &&
    (!search || i.name.toLowerCase().includes(search)));
  const dir = sort.asc ? 1 : -1;
  items = items.slice().sort((a, b) => {
    const x = a[sort.key], y = b[sort.key];
    if (x == null && y == null) return 0;
    if (x == null) return 1;
    if (y == null) return -1;
    return (typeof x === "string" ? x.localeCompare(y) : x - y) * dir;
  });
  return items;
}

function cell(text, cls) {
  const td = document.createElement("td");
  if (cls) td.className = cls;
  td.textContent = text;
  return td;
}

function render() {
  if (!state.data) return;
  renderTiles();
  document.querySelectorAll("th[data-sort]").forEach((th) => {
    th.classList.toggle("sorted", th.dataset.sort === state.sort.key);
    th.classList.toggle("asc", th.dataset.sort === state.sort.key && state.sort.asc);
  });
  const items = visibleItems();
  const volUnit = state.unit === "auto" ? "div" : state.unit;
  const sparkHours = 168;
  const rows = items.map((it) => {
    const tr = document.createElement("tr");
    if (it.thin) tr.classList.add("thin");
    if (it.id === state.selected) tr.classList.add("selected");

    const name = document.createElement("td");
    name.className = "name";
    name.append(document.createTextNode(it.name));
    if (it.thin) { const b = document.createElement("span"); b.className = "badge"; b.textContent = "thin"; b.title = "Few markets or little volume: price is noisy"; name.append(b); }
    const cls = document.createElement("span"); cls.className = "cls"; cls.textContent = prettyClass(it.class);
    name.append(cls);

    const unit = pickUnit(it.price, it.id);
    const price = document.createElement("td");
    price.append(document.createTextNode(fmtNum(convert(it.price, unit))));
    const u = document.createElement("span"); u.className = "unit"; u.textContent = UNIT_LABEL[unit]; price.append(u);

    const p1 = fmtPct(it.chg_1h), p24 = fmtPct(it.chg_24h);

    const sparkTd = document.createElement("td");
    const svg = document.createElementNS("http://www.w3.org/2000/svg", "svg");
    svg.setAttribute("class", "spark"); svg.setAttribute("viewBox", "0 0 100 26"); svg.setAttribute("preserveAspectRatio", "none");
    const path = document.createElementNS("http://www.w3.org/2000/svg", "path");
    path.setAttribute("d", sparkPath(seriesIn(it.history, unit).slice(-sparkHours), 100, 26));
    path.setAttribute("vector-effect", "non-scaling-stroke");
    svg.append(path); sparkTd.append(svg);

    const vol = document.createElement("td");
    vol.className = "hide-sm";
    vol.append(document.createTextNode(fmtNum(convert(it.volume_24h, volUnit))));
    const vu = document.createElement("span"); vu.className = "unit"; vu.textContent = UNIT_LABEL[volUnit]; vol.append(vu);

    const fcCells = FC_H.map((h) => { const f = fmtFc(it[`fc_${h}h`]); return cell(f.text, h === 6 ? f.cls : `${f.cls} hide-sm`); });
    tr.append(name, price, cell(p1.text, p1.cls), cell(p24.text, p24.cls), sparkTd, ...fcCells, vol, cell(String(it.n_pairs), "hide-sm"));
    tr.addEventListener("click", () => (state.selected === it.id ? closeDetail() : openDetail(it.id)));
    return tr;
  });
  $("rows").replaceChildren(...rows);
  $("empty").hidden = items.length > 0;
}

// ---------- detail chart ----------

function openDetail(id) {
  const it = state.data.items.find((i) => i.id === id);
  if (!it) return;
  state.selected = id;
  $("detail").hidden = false;
  $("detailName").textContent = it.name;
  const parts = ["ex", "div", "chaos"].map((u) => `<b>${fmtNum(convert(it.price, u))}</b> ${UNIT_LABEL[u]}`);
  $("detailPrices").innerHTML = parts.join(" · ");
  const notes = [`Priced from ${it.n_pairs} market${it.n_pairs === 1 ? "" : "s"} in its last hour (${fmtTime(it.last_seen)}).`];
  if (it.thin) notes.push("Thinly traded: treat the price as rough.");
  notes.push("Gaps are hours with no trades.");
  if (hasFc(it)) {
    const f = FC_H.map((h) => `${h}h ${fmtFc(it[`fc_${h}h`]).text}`).join(", ");
    notes.push(`Dashed: GRU forecast from the last hour (${f}). It's a lean, not a promise: typical misses are bigger than these moves.`);
  }
  $("detailNote").textContent = notes.join(" ");
  drawChart();
  render();
  $("detail").scrollIntoView({ behavior: "smooth", block: "nearest" });
}

function closeDetail() {
  state.selected = null;
  $("detail").hidden = true;
  render();
}

function niceTicks(lo, hi, count = 5) {
  const span = hi - lo || Math.abs(hi) || 1;
  const raw = span / count, mag = Math.pow(10, Math.floor(Math.log10(raw)));
  const step = [1, 2, 2.5, 5, 10].map((m) => m * mag).find((s) => span / s <= count) || 10 * mag;
  const ticks = [];
  for (let v = Math.ceil(lo / step) * step; v <= hi + step * 1e-9; v += step) ticks.push(+v.toPrecision(12));
  ticks.step = step;
  return ticks;
}

function fmtTick(v, step) {
  const dec = Math.max(0, -Math.floor(Math.log10(step) + 1e-9) + (String(step / Math.pow(10, Math.floor(Math.log10(step)))).includes(".") ? 1 : 0));
  return v.toLocaleString(undefined, { minimumFractionDigits: Math.min(dec, 6), maximumFractionDigits: Math.min(dec, 6) });
}

function drawChart() {
  const it = state.data.items.find((i) => i.id === state.selected);
  const box = $("chart");
  if (!it) { box.replaceChildren(); return; }
  const unit = pickUnit(it.price, it.id);
  const vals = seriesIn(it.history, unit);
  const hours = state.data.hours;
  const W = box.clientWidth || 800, H = box.clientHeight || 280;
  const m = { l: 56, r: 12, t: 10, b: 26 };
  const iw = W - m.l - m.r, ih = H - m.t - m.b;
  // Forecast points (same unit, latest Divine/Chaos rate held constant) after the last hour.
  const last = vals.length - 1;
  const fcPts = hasFc(it) && vals[last] != null
    ? FC_H.filter((h) => it[`fc_${h}h`] != null).map((h) => [last + h, vals[last] * (1 + it[`fc_${h}h`] / 100), h])
    : [];
  const present = vals.filter((v) => v != null).concat(fcPts.map((p) => p[1]));
  if (!present.length) { box.textContent = "No history."; return; }
  let lo = Math.min(...present), hi = Math.max(...present);
  const pad = (hi - lo) * 0.08 || hi * 0.05 || 1;
  lo = Math.max(0, lo - pad); hi += pad;
  const step = niceTicks(lo, hi).step;
  lo = Math.max(0, Math.floor(lo / step) * step); hi = Math.ceil(hi / step) * step;
  const ticks = niceTicks(lo, hi);
  ticks.step = step;
  const n = Math.max(vals.length - 1 + (fcPts.length ? Math.max(...fcPts.map((p) => p[0] - last)) : 0), 1);
  const x = (i) => m.l + (i / n) * iw;
  const y = (v) => m.t + ih - ((v - lo) / (hi - lo)) * ih;

  const NS = "http://www.w3.org/2000/svg";
  const el = (tag, attrs = {}, parent) => {
    const e = document.createElementNS(NS, tag);
    for (const [k, v] of Object.entries(attrs)) e.setAttribute(k, v);
    if (parent) parent.append(e);
    return e;
  };
  const svg = el("svg", { viewBox: `0 0 ${W} ${H}`, role: "img", "aria-label": `${it.name} price history in ${UNIT_LABEL[unit]}` });
  const axis = el("g", { class: "axis" }, svg);
  ticks.forEach((t) => {
    el("line", { class: "gridline", x1: m.l, x2: W - m.r, y1: y(t), y2: y(t) }, axis);
    const tx = el("text", { x: m.l - 8, y: y(t) + 4, "text-anchor": "end" }, axis);
    tx.textContent = `${fmtTick(t, ticks.step)} ${UNIT_LABEL[unit]}`;
  });
  // x labels: one per day at local midnight, thinned to fit.
  const dayIdx = hours.map((h, i) => [new Date(h), i]).filter(([d]) => d.getHours() === 0).map(([, i]) => i);
  const every = Math.ceil(dayIdx.length / Math.max(1, Math.floor(iw / 80)));
  dayIdx.filter((_, k) => k % every === 0).forEach((i) => {
    const tx = el("text", { x: x(i), y: H - 6, "text-anchor": "middle" }, axis);
    tx.textContent = new Date(hours[i]).toLocaleDateString(undefined, { month: "short", day: "numeric" });
  });

  let d = "", prev = -2;
  vals.forEach((v, i) => {
    if (v == null) return;
    d += `${i === prev + 1 ? "L" : "M"}${x(i).toFixed(1)},${y(v).toFixed(1)}`;
    prev = i;
  });
  if (fcPts.length) {
    el("rect", { class: "fczone", x: x(last), y: m.t, width: x(n) - x(last), height: ih }, svg);
    const fd = `M${x(last).toFixed(1)},${y(vals[last]).toFixed(1)}` + fcPts.map(([i, v]) => `L${x(i).toFixed(1)},${y(v).toFixed(1)}`).join("");
    el("path", { class: "fcline", d: fd }, svg);
    fcPts.forEach(([i, v, h]) => {
      const c = el("circle", { class: "fcdot", cx: x(i), cy: y(v), r: 4 }, svg);
      const t = el("title", {}, c);
      t.textContent = `Forecast +${h}h: ${fmtNum(v)} ${UNIT_LABEL[unit]} (${fmtFc(it[`fc_${h}h`]).text})`;
    });
  }
  el("path", { class: "line", d }, svg);

  const cross = el("line", { class: "cross", y1: m.t, y2: m.t + ih, visibility: "hidden" }, svg);
  const dot = el("circle", { class: "dot", r: 4.5, visibility: "hidden" }, svg);
  const hit = el("rect", { x: m.l, y: 0, width: x(last) - m.l, height: H, fill: "transparent" }, svg);
  const tip = document.createElement("div");
  tip.className = "tooltip"; tip.hidden = true;

  hit.addEventListener("mousemove", (ev) => {
    const r = svg.getBoundingClientRect();
    const px = ((ev.clientX - r.left) / r.width) * W;
    let i = Math.round(((px - m.l) / iw) * n);
    i = Math.max(0, Math.min(vals.length - 1, i));
    // Snap to the nearest hour that has a price.
    let j = i, k = i;
    while (j >= 0 && vals[j] == null) j--;
    while (k < vals.length && vals[k] == null) k++;
    i = j < 0 ? k : k >= vals.length ? j : (i - j <= k - i ? j : k);
    if (i < 0 || i >= vals.length || vals[i] == null) return;
    cross.setAttribute("x1", x(i)); cross.setAttribute("x2", x(i)); cross.setAttribute("visibility", "visible");
    dot.setAttribute("cx", x(i)); dot.setAttribute("cy", y(vals[i])); dot.setAttribute("visibility", "visible");
    tip.hidden = false;
    tip.replaceChildren();
    const t = document.createElement("div"); t.className = "t"; t.textContent = fmtTime(hours[i]);
    const v = document.createElement("div"); v.textContent = `${fmtNum(vals[i])} ${UNIT_LABEL[unit]}`;
    tip.append(t, v);
    tip.style.left = `${(x(i) / W) * 100}%`;
    tip.style.top = `${(y(vals[i]) / H) * 100}%`;
  });
  hit.addEventListener("mouseleave", () => {
    tip.hidden = true; cross.setAttribute("visibility", "hidden"); dot.setAttribute("visibility", "hidden");
  });
  box.replaceChildren(svg, tip);
}

init();
