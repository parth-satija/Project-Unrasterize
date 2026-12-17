/**
 * Benchmarks section of the docs site, generated at build time.
 *
 * Reads the exports of the engine's "Full benchmark" (impostor_trt/bench_results/<run>/), and writes into _site:
 *   docs/benchmarks/latest.md          newest run: every table, chart, sheet and video
 *   docs/benchmarks/all-runs.md        one row per run, side by side
 *   docs/benchmarks/runs/<run>.md      every older run, same layout as "latest"
 *   docs/benchmarks/data/<run>/...     csv, summary, scene.csv, sheets, videos, comparisons (never raw.bin)
 * and adds them to the "Benchmarks" nav group. The static pages (overview, methodology, metrics) are ordinary
 * markdown in docs/benchmarks/.
 *
 * A folder counts as a full benchmark when it has <name>_summary.txt, <name>.csv and a report.html.
 * "Newest" = run.json (written by tools/bench_visuals.py), else the summary file's modification time.
 *
 * Re-run the full benchmark, then rebuild (node scripts/build-site.mjs, or push: the Pages workflow does it).
 * No dependencies, Node 18+.
 */
import { promises as fs } from 'node:fs';
import path from 'node:path';

const BENCH_ROOT = 'impostor_trt/bench_results';
const PAGE_DIR = 'docs/benchmarks';
const LIMIT_FALLBACK_MS = 16.7;
// co<digit>[name] or fu<digits>, then _s<steps>k_a<n>_r<n>: the same rule as bench_all::is_release_name in the engine
const RELEASE_NAME = /^(?:co\d+[a-z]*|fu\d+)_s\d+k_a\d+_r\d+$/;

// key, label used in the summary file, short name, unit, direction, decimals, table group
const Q = [
  ['psnr', 'PSNR, composited (dB, up)', 'PSNR, composited', 'dB', 'up', 2, 'Colour'],
  ['psnr_fg', 'PSNR, foreground (dB, up)', 'PSNR, foreground', 'dB', 'up', 2, 'Colour'],
  ['ssim', 'SSIM (up)', 'SSIM', '', 'up', 4, 'Colour'],
  ['lpips', 'LPIPS alex (down)', 'LPIPS (AlexNet)', '', 'down', 4, 'Colour'],
  ['mae', 'RGB MAE (down)', 'RGB MAE', '', 'down', 4, 'Colour'],
  ['iou', 'Alpha IoU (up)', 'Alpha IoU', '', 'up', 4, 'Alpha'],
  ['alpha_mae', 'Alpha MAE (down)', 'Alpha MAE', '', 'down', 4, 'Alpha'],
  ['depth_l1', 'Depth L1 (R, down)', 'Depth L1', 'R', 'down', 4, 'Depth'],
  ['depth_rmse', 'Depth RMSE (R, down)', 'Depth RMSE', 'R', 'down', 4, 'Depth'],
  ['normal_deg', 'Normal error, mean (deg, down)', 'Normal error, mean', '°', 'down', 2, 'Normals'],
  ['normal_med', 'Normal error, median (deg, down)', 'Normal error, median', '°', 'down', 2, 'Normals'],
  ['normal_11', 'Normals within 11.25 deg (%, up)', 'Normals within 11.25°', '%', 'up', 2, 'Normals'],
  ['normal_30', 'Normals within 30 deg (%, up)', 'Normals within 30°', '%', 'up', 2, 'Normals'],
  ['glow_core', 'Glow core (signed, 0 best)', 'Glow, core', '', 'zero', 4, 'Glow'],
  ['glow_rim', 'Glow rim (signed, 0 best)', 'Glow, rim', '', 'zero', 4, 'Glow'],
  ['glow_halo', 'Glow halo (signed, 0 best)', 'Glow, halo', '', 'zero', 4, 'Glow'],
  ['glow_gain', 'Contrast gain (1 best)', 'Contrast gain', '', 'one', 4, 'Glow'],
  ['line_f1_1', 'Line F1 within 1 px (up)', 'Line F1, 1 px', '', 'up', 4, 'Outline'],
  ['line_f1_2', 'Line F1 within 2 px (up)', 'Line F1, 2 px', '', 'up', 4, 'Outline'],
  ['line_prec_2', 'Line precision, 2 px (up)', 'Line precision, 2 px', '', 'up', 4, 'Outline'],
  ['line_rec_2', 'Line recall, 2 px (up)', 'Line recall, 2 px', '', 'up', 4, 'Outline'],
  ['line_chamfer', 'Line chamfer distance (px, down)', 'Chamfer distance', 'px', 'down', 3, 'Outline'],
  ['line_hd95', 'Line Hausdorff 95% (px, down)', 'Hausdorff 95%', 'px', 'down', 3, 'Outline'],
].map(([key, sum, name, unit, dir, dec, grp]) => ({ key, sum, name, unit, dir, dec, grp }));
const QBY = Object.fromEntries(Q.map((q) => [q.key, q]));
const QBYSUM = Object.fromEntries(Q.map((q) => [q.sum, q]));
const DIR = { up: '↑ higher', down: '↓ lower', zero: '→ 0', one: '→ 1' };

const PALETTE = ['#16a34a', '#2563eb', '#d97706', '#7c3aed', '#dc2626', '#0891b2', '#db2777'];
const BAND_COLOR = { near: '#dc2626', mid: '#d97706', far: '#2563eb', all: '#16a34a' };
const BAND_ORDER = ['near', 'mid', 'far', 'all'];
const W = 760;

// ------------------------------------------------------------------ small helpers
const esc = (s) => String(s).replace(/[&<>"']/g, (c) => ({ '&': '&amp;', '<': '&lt;', '>': '&gt;', '"': '&quot;', "'": '&#39;' }[c]));
const unesc = (s) => String(s).replace(/&lt;/g, '<').replace(/&gt;/g, '>').replace(/&quot;/g, '"').replace(/&#x27;|&#39;/g, "'").replace(/&amp;/g, '&');
const cell = (s) => String(s).replace(/\|/g, '\\|').replace(/\r?\n/g, ' ');
const num = (v, d = 3) => (Number.isFinite(v) ? v.toFixed(d) : '–');
const trimNum = (v) => String(+v.toFixed(3));
const slugOf = (s) => s.toLowerCase().replace(/[^a-z0-9._-]+/g, '-').replace(/^-+|-+$/g, '') || 'run';
const stat = (p) => fs.stat(p).catch(() => null);
const readText = (p) => fs.readFile(p, 'utf8').catch(() => null);
const mean = (v) => v.reduce((a, b) => a + b, 0) / v.length;
const sdOf = (v) => { const m = mean(v); return Math.sqrt(mean(v.map((x) => (x - m) ** 2))); };
const finite = (v) => v.filter(Number.isFinite);
const splitLabel = (s) => (/^val/i.test(s || '') ? 'held-out (VAL)' : s ? 'trained' : 'unknown split');
const isVal = (s) => /^val/i.test(s || '');

function fmtDate(iso) {
  const d = new Date(iso);
  if (Number.isNaN(d.getTime())) return String(iso);
  return d.toISOString().replace('T', ' ').replace(/:\d\d(\.\d+)?Z$/, ' UTC');
}

function table(head, rows, align = []) {
  const sep = head.map((_, i) => (align[i] === 'r' ? '---:' : align[i] === 'c' ? ':---:' : '---'));
  return [`| ${head.map(cell).join(' | ')} |`, `| ${sep.join(' | ')} |`, ...rows.map((r) => `| ${r.map(cell).join(' | ')} |`)].join('\n');
}

// ------------------------------------------------------------------ parsing
function parseDist(s) {
  const m = s && s.match(/mean\s+([\d.]+)\s*\|\s*p50\s+([\d.]+)\s*\|\s*p95\s+([\d.]+)\s*\|\s*p99\s+([\d.]+)/);
  return m ? { mean: +m[1], p50: +m[2], p95: +m[3], p99: +m[4] } : null;
}

function parseSummary(text) {
  const lines = text.split(/\r?\n/);
  const parts = (lines[0] || '').replace(/^Checkpoint:\s*/, '').split(' | ').map((s) => s.trim());
  const info = {
    path: parts[0] || '', file: parts[1] || '', arch: parts[2] || '', weights: parts[3] || '',
    k: (parts[4] || '').replace(/^K=/, ''), step: (parts[5] || '').replace(/^step\s*/, ''),
    best: (parts[6] || '').replace(/^best val PSNR\s*/, ''),
  };
  const sections = [];
  let cur = null;
  for (const line of lines.slice(1)) {
    const h = line.match(/^==\s*(\d+)\s*px\s*==/);
    if (h) { cur = { res: +h[1], quality: {}, perf: [] }; sections.push(cur); continue; }
    if (!cur || !line.trim()) continue;
    const i = line.lastIndexOf(': ');
    if (i < 0) continue;
    const k = line.slice(0, i).trim();
    const v = line.slice(i + 2).trim();
    const q = QBYSUM[k];
    if (q) {
      const m = v.match(/^(-?[\d.]+(?:e-?\d+)?)\s*\(sd\s*([\d.]+(?:e-?\d+)?)\)/i);
      if (m) cur.quality[q.key] = { mean: +m[1], sd: +m[2] };
    } else {
      cur.perf.push([k, v]);
    }
  }
  for (const s of sections) {
    const get = (k) => (s.perf.find((p) => p[0] === k) || [])[1];
    s.fps = parseFloat(get('Throughput (FPS)'));
    s.wall = parseDist(get('Frame time, wall (ms)'));
    s.gpu = parseDist(get('Frame time, GPU (ms)'));
    s.latency = parseDist(get('Latency, one frame (ms)'));
    s.stages = s.perf.map(([k, v]) => [k.match(/^Stage:\s*(.+?)\s*\(ms\)$/), v]).filter(([m]) => m).map(([m, v]) => ({ name: m[1], ms: parseFloat(v) }));
    const mem = (get('GPU memory, whole device (used, total)') || '').match(/(\d+)\s*MiB,\s*(\d+)\s*MiB/);
    s.mem = mem ? { used: +mem[1], total: +mem[2] } : null;
    s.gpuName = get('GPU') || '';
    s.trt = get('TensorRT') || '';
  }
  return { info, sections };
}

function parseCsv(text) {
  const lines = (text || '').split(/\r?\n/).filter(Boolean);
  if (!lines.length) return [];
  const head = lines[0].split(',');
  return lines.slice(1).map((l) => {
    const c = l.split(',');
    const r = { res: +c[0], asset: c[1], view: +c[2], m: {} };
    head.slice(3).forEach((k, i) => { r.m[k] = c[3 + i] === undefined || c[3 + i] === '' ? NaN : +c[3 + i]; });
    return r;
  });
}

function parseScene(text) {
  const lines = (text || '').split(/\r?\n/).filter(Boolean);
  if (lines.length < 2) return [];
  const head = lines[0].split(',');
  return lines.slice(1).map((l) => {
    const c = l.split(',');
    const o = {};
    head.forEach((k, i) => { o[k] = k === 'band' ? c[i] : parseFloat(c[i]); });
    return o;
  });
}

/** The report.html of tools/bench_visuals.py: which asset was held out, which views were best / median / worst, which files exist. */
function parseReport(html) {
  const blocks = [];
  const re = /<h2>([^<]+?) at (\d+)px \((\w+)\)<\/h2>([\s\S]*?)(?=<h2>|$)/g;
  let m;
  while ((m = re.exec(html))) {
    const body = m[4];
    const b = { asset: unesc(m[1]), res: +m[2], split: m[3], picks: [], video: null, compares: [] };
    for (const p of body.matchAll(/<h4>(best|median|worst) \(view (\d+)\)<\/h4><img src='([^']+)'>/g)) b.picks.push({ kind: p[1], view: +p[2], img: p[3] });
    const v = body.match(/<a href='([^']+)'>video across all views<\/a>/);
    if (v) b.video = v[1];
    for (const c of body.matchAll(/<h4>vs (.+?)<\/h4><img src='([^']+)'><p><a href='([^']+)'>comparison video<\/a>/g)) b.compares.push({ name: unesc(c[1]), img: c[2], video: c[3] });
    blocks.push(b);
  }
  const sv = html.match(/<a href='([^']+)'>scene load video<\/a>/);
  return { blocks, sceneVideo: sv ? sv[1] : null };
}

// ------------------------------------------------------------------ run discovery
async function loadRun(dir, folder) {
  const names = await fs.readdir(dir).catch(() => []);
  const summaryName = names.find((n) => n.endsWith('_summary.txt'));
  if (!summaryName || !names.includes('report.html')) return null;
  const stem = summaryName.slice(0, -'_summary.txt'.length);
  const summaryText = await readText(path.join(dir, summaryName));
  if (!summaryText) return null;
  const csvName = names.includes(`${stem}.csv`) ? `${stem}.csv` : names.find((n) => n.endsWith('.csv') && n !== 'scene.csv') || null;

  let finished = null;
  try { finished = JSON.parse(await fs.readFile(path.join(dir, 'run.json'), 'utf8')).finished || null; } catch { /* optional */ }
  if (!finished) {
    const st = await stat(path.join(dir, summaryName));
    finished = st ? st.mtime.toISOString() : new Date(0).toISOString();
  }
  const report = parseReport((await readText(path.join(dir, 'report.html'))) || '');
  const rows = csvName ? parseCsv(await readText(path.join(dir, csvName))) : [];
  const scene = parseScene(await readText(path.join(dir, 'scene.csv')));
  const sum = parseSummary(summaryText);
  if (!sum.sections.length) return null;
  // only properly named checkpoints (co1_s50k_a60_r2.pt): working ones such as ckpt_last.pt or epoch000.pt stay off the site
  const ckptFile = (sum.info.file || sum.info.path.split(/[\\/]/).pop() || '').replace(/\.[^.]+$/, '');
  if (!RELEASE_NAME.test(ckptFile)) return null;
  const rm = ckptFile.match(/^(.*)_r(\d+)$/);

  const splits = {};
  for (const b of report.blocks) splits[b.asset] = b.split;
  return {
    folder, dir, slug: slugOf(folder), finished, summaryName, csvName, hasScene: names.includes('scene.csv'),
    family: rm[1], rev: +rm[2],
    info: sum.info, sections: sum.sections.sort((a, b) => a.res - b.res), rows, scene, report, splits,
    topRes: Math.max(...sum.sections.map((s) => s.res)),
    hasQuality: sum.sections.some((s) => Object.keys(s.quality).length > 0),
    // Fu7 / Fu8 / Fu9 draw outlines: line metrics and pre-drawn canvases instead of image metrics
    curves: sum.sections.some((s) => Object.keys(s.quality).some((k) => k.startsWith('line_'))),
  };
}

async function discoverRuns(root) {
  const base = path.join(root, ...BENCH_ROOT.split('/'));
  const entries = await fs.readdir(base, { withFileTypes: true }).catch(() => []);
  const runs = [];
  for (const e of entries) {
    if (!e.isDirectory() || e.name.startsWith('.')) continue;
    const r = await loadRun(path.join(base, e.name), e.name);
    if (r) runs.push(r);
  }
  runs.sort((a, b) => new Date(b.finished) - new Date(a.finished) || a.folder.localeCompare(b.folder));
  // only the highest revision (_r<N>) of each model; on equal revisions the newest run wins (runs are sorted newest first)
  const top = new Map();
  for (const r of runs) if (!top.has(r.family) || r.rev > top.get(r.family).rev) top.set(r.family, r);
  return runs.filter((r) => top.get(r.family) === r);
}

function sceneCapacity(run) {
  const out = {};
  for (const r of run.scene) {
    const limit = Number.isFinite(r.limit_ms) ? r.limit_ms : LIMIT_FALLBACK_MS;
    if (r.moving_p95_ms <= limit) out[r.band] = Math.max(out[r.band] || 0, r.drawn);
  }
  for (const b of new Set(run.scene.map((r) => r.band))) out[b] = out[b] || 0;
  return out;
}

// ------------------------------------------------------------------ charts (inline SVG, one line each so markdown keeps them as one HTML block)
function niceRange(lo, hi, n = 5) {
  if (!(hi > lo)) hi = lo + 1;
  const raw = (hi - lo) / n;
  const mag = 10 ** Math.floor(Math.log10(raw));
  const norm = raw / mag;
  const step = (norm <= 1 ? 1 : norm <= 2 ? 2 : norm <= 5 ? 5 : 10) * mag;
  const a = Math.floor(lo / step + 1e-9) * step;
  const b = Math.ceil(hi / step - 1e-9) * step;
  const ticks = [];
  for (let v = a; v <= b + step * 1e-6; v += step) ticks.push(+v.toFixed(10));
  return { lo: a, hi: b, ticks };
}

function figure(svg, caption, legend) {
  const lg = legend && legend.length
    ? `<div class="bench-legend">${legend.map((l) => `<span><i style="background:${l.color}"></i>${esc(l.name)}</span>`).join('')}</div>`
    : '';
  return `<figure class="bench-chart">${lg}${svg}${caption ? `<figcaption>${esc(caption)}</figcaption>` : ''}</figure>`;
}

function hbarChart(items, { caption, fmt = (v) => num(v, 3), labelW = 170 }) {
  const rowH = 28, top = 8, h = top * 2 + items.length * rowH;
  const max = Math.max(...items.map((i) => i.value), 1e-9);
  const plotW = W - labelW - 110;
  let b = '';
  items.forEach((it, i) => {
    const y = top + i * rowH;
    const bw = Math.max(1, (it.value / max) * plotW);
    b += `<text class="bc-label" x="${labelW - 8}" y="${y + rowH / 2 + 4}" text-anchor="end">${esc(it.label)}</text>`;
    b += `<rect x="${labelW}" y="${y + 4}" width="${bw.toFixed(1)}" height="${rowH - 8}" rx="4" fill="${it.color || PALETTE[0]}"><title>${esc(it.label)}: ${esc(fmt(it.value))}</title></rect>`;
    b += `<text class="bc-value" x="${(labelW + bw + 6).toFixed(1)}" y="${y + rowH / 2 + 4}">${esc(fmt(it.value))}${it.note ? ` <tspan class="bc-note">${esc(it.note)}</tspan>` : ''}</text>`;
  });
  return figure(`<svg viewBox="0 0 ${W} ${h}" role="img" aria-label="${esc(caption)}">${b}</svg>`, caption);
}

function groupedBars(groups, names, { caption, unit = '', fmt = (v) => num(v, 3) }) {
  const H = 300, l = 56, r = 16, t = 18, bt = 44;
  const pw = W - l - r, ph = H - t - bt;
  const vals = groups.flatMap((g) => finite(g.values));
  const { hi, ticks } = niceRange(0, Math.max(...vals, 1e-9));
  const y = (v) => t + ph - (v / hi) * ph;
  let b = '';
  for (const tk of ticks) b += `<line class="bc-grid" x1="${l}" x2="${W - r}" y1="${y(tk).toFixed(1)}" y2="${y(tk).toFixed(1)}"/><text class="bc-tick" x="${l - 8}" y="${(y(tk) + 4).toFixed(1)}" text-anchor="end">${trimNum(tk)}</text>`;
  const gw = pw / groups.length;
  const bw = Math.min(34, (gw * 0.8) / names.length);
  groups.forEach((g, gi) => {
    const x0 = l + gi * gw + (gw - bw * names.length) / 2;
    g.values.forEach((v, i) => {
      if (!Number.isFinite(v)) return;
      const x = x0 + i * bw;
      b += `<rect x="${(x + 1).toFixed(1)}" y="${y(v).toFixed(1)}" width="${(bw - 2).toFixed(1)}" height="${(t + ph - y(v)).toFixed(1)}" rx="2" fill="${PALETTE[i % PALETTE.length]}"><title>${esc(g.label)} · ${esc(names[i])}: ${esc(fmt(v))}${unit ? ' ' + esc(unit) : ''}</title></rect>`;
      if (bw >= 22) b += `<text class="bc-small" x="${(x + bw / 2).toFixed(1)}" y="${(y(v) - 4).toFixed(1)}" text-anchor="middle">${esc(trimNum(v))}</text>`;
    });
    b += `<text class="bc-label" x="${(l + gi * gw + gw / 2).toFixed(1)}" y="${H - 18}" text-anchor="middle">${esc(g.label)}</text>`;
  });
  if (unit) b += `<text class="bc-tick" x="${l}" y="${t - 6}">${esc(unit)}</text>`;
  const legend = names.map((n, i) => ({ name: n, color: PALETTE[i % PALETTE.length] }));
  return figure(`<svg viewBox="0 0 ${W} ${H}" role="img" aria-label="${esc(caption)}">${b}</svg>`, caption, legend);
}

/** series: [{name, color, points: [{x, y}], dashed}]; hlines: [{y, label, color}] */
function lineChart(series, { caption, xLabel = '', yLabel = '', xLog = false, xTicks = null, yFrom0 = true, hlines = [], fmt = (v) => num(v, 3), legend = true }) {
  const H = 320, l = 62, r = 22, t = 20, bt = 54;
  const pw = W - l - r, ph = H - t - bt;
  const pts = series.flatMap((s) => s.points).filter((p) => Number.isFinite(p.x) && Number.isFinite(p.y));
  if (!pts.length) return '';
  const X = (v) => (xLog ? Math.log2(v) : v);
  const xs = pts.map((p) => X(p.x));
  let xlo = Math.min(...xs), xhi = Math.max(...xs);
  if (xhi === xlo) { xlo -= 1; xhi += 1; }
  const ys = pts.map((p) => p.y).concat(hlines.map((h) => h.y));
  const yr = niceRange(yFrom0 ? 0 : Math.min(...ys), Math.max(...ys));
  const px = (v) => l + ((X(v) - xlo) / (xhi - xlo)) * pw;
  const py = (v) => t + ph - ((v - yr.lo) / (yr.hi - yr.lo)) * ph;
  let b = '';
  for (const tk of yr.ticks) b += `<line class="bc-grid" x1="${l}" x2="${W - r}" y1="${py(tk).toFixed(1)}" y2="${py(tk).toFixed(1)}"/><text class="bc-tick" x="${l - 8}" y="${(py(tk) + 4).toFixed(1)}" text-anchor="end">${trimNum(tk)}</text>`;
  const xt = xTicks || (() => {
    const n = 6, out = [];
    const raw = xs.length ? [...new Set(pts.map((p) => p.x))].sort((a, c) => a - c) : [];
    if (raw.length <= n) return raw;
    for (let i = 0; i < n; i++) out.push(raw[Math.round((i * (raw.length - 1)) / (n - 1))]);
    return [...new Set(out)];
  })();
  for (const v of xt) b += `<line class="bc-grid bc-vgrid" x1="${px(v).toFixed(1)}" x2="${px(v).toFixed(1)}" y1="${t}" y2="${t + ph}"/><text class="bc-tick" x="${px(v).toFixed(1)}" y="${t + ph + 18}" text-anchor="middle">${esc(trimNum(v))}</text>`;
  for (const h of hlines) {
    b += `<line class="bc-limit" x1="${l}" x2="${W - r}" y1="${py(h.y).toFixed(1)}" y2="${py(h.y).toFixed(1)}" stroke="${h.color || '#dc2626'}"/>`;
    b += `<text class="bc-small" x="${W - r - 4}" y="${(py(h.y) - 5).toFixed(1)}" text-anchor="end" style="fill:${h.color || '#dc2626'}">${esc(h.label)}</text>`;
  }
  series.forEach((s, si) => {
    const color = s.color || PALETTE[si % PALETTE.length];
    const p = s.points.filter((q) => Number.isFinite(q.x) && Number.isFinite(q.y)).sort((a, c) => a.x - c.x);
    if (!p.length) return;
    b += `<polyline fill="none" stroke="${color}" stroke-width="2" stroke-linejoin="round"${s.dashed ? ' stroke-dasharray="5 4"' : ''} points="${p.map((q) => `${px(q.x).toFixed(1)},${py(q.y).toFixed(1)}`).join(' ')}"/>`;
    if (p.length <= 40) for (const q of p) b += `<circle cx="${px(q.x).toFixed(1)}" cy="${py(q.y).toFixed(1)}" r="3.2" fill="${color}"><title>${esc(s.name)} · ${esc(xLabel || 'x')} ${esc(trimNum(q.x))}: ${esc(fmt(q.y))}</title></circle>`;
  });
  if (xLabel) b += `<text class="bc-axis" x="${l + pw / 2}" y="${H - 10}" text-anchor="middle">${esc(xLabel)}</text>`;
  if (yLabel) b += `<text class="bc-axis" x="14" y="${t + ph / 2}" text-anchor="middle" transform="rotate(-90 14 ${t + ph / 2})">${esc(yLabel)}</text>`;
  const lg = legend ? series.map((s, i) => ({ name: s.name, color: s.color || PALETTE[i % PALETTE.length] })) : null;
  return figure(`<svg viewBox="0 0 ${W} ${H}" role="img" aria-label="${esc(caption)}">${b}</svg>`, caption, lg);
}

function cards(items) {
  return `<div class="bench-cards">${items.map((c) => `<div class="bench-card"><div class="bench-card-value">${esc(c.value)}</div><div class="bench-card-label">${esc(c.label)}</div>${c.sub ? `<div class="bench-card-sub">${esc(c.sub)}</div>` : ''}</div>`).join('')}</div>`;
}

// ------------------------------------------------------------------ run page
function groupBy(rows, keyFn) {
  const m = new Map();
  for (const r of rows) { const k = keyFn(r); if (!m.has(k)) m.set(k, []); m.get(k).push(r); }
  return m;
}

function metricStats(rows) {
  const out = {};
  for (const q of Q) {
    const v = finite(rows.map((r) => r.m[q.key]));
    if (v.length) out[q.key] = { mean: mean(v), sd: sdOf(v), n: v.length };
  }
  return out;
}

const fq = (q, v) => (v ? `${num(v.mean, q.dec)} ± ${num(v.sd, q.dec)}` : '–');

function renderRun(run, copied, ctx) {
  const L = [];
  const top = run.sections.find((s) => s.res === run.topRes);
  const up = ctx.latest ? '' : '../'; // older runs live one folder deeper (runs/<run>.md)
  const data = (rel) => `${up}data/${run.slug}/${rel}`;
  const has = (rel) => copied.has(rel);
  const multi = run.sections.length > 1;
  const resList = run.sections.map((s) => s.res);

  // on the latest page the title and the model selector are written once by renderLatest; each model is a panel without its own H1
  if (!ctx.panel) L.push(`# ${ctx.latest ? 'Latest benchmark results' : `Benchmark run: ${run.folder}`}`, '');
  L.push(`<p class="lead">${esc(run.info.arch || 'Model')} · ${esc(run.info.weights)} · step ${esc(run.info.step || '?')} · ${esc(fmtDate(run.finished))}</p>`);
  L.push('');
  L.push('> [!NOTE]');
  if (ctx.latest) {
    L.push(`> This page is generated from \`${BENCH_ROOT}/${run.folder}\` every time the site is built, so it always shows the newest full benchmark of each model. Switch model with the selector at the top; every run is listed under [all runs](all-runs.md). How the numbers are measured: [methodology](02-methodology.md) and [metric reference](03-metrics.md).`);
  } else {
    L.push(`> An earlier full benchmark (\`${BENCH_ROOT}/${run.folder}\`). Every model's newest run is on [latest results](${up}latest.md), which has a model selector; all runs are compared in [all runs](${up}all-runs.md).`);
  }

  // ---- model card
  L.push('', '## Model and run', '');
  const meta = [
    ['Architecture', run.info.arch || '–'],
    ['Checkpoint', `\`${run.info.path || run.info.file}\``],
    ['Weights and precision', run.info.weights || '–'],
    ['Source views K', run.info.k || '–'],
    ['Training step', run.info.step || '–'],
    ['Best validation PSNR (training)', run.info.best && run.info.best !== '?' ? `${run.info.best} dB` : '–'],
    ['Finished', fmtDate(run.finished)],
    ['Resolutions benchmarked', resList.map((r) => `${r} px`).join(', ')],
  ];
  if (top.gpuName) meta.push(['GPU', top.gpuName]);
  if (top.trt) meta.push(['TensorRT', top.trt]);
  if (top.mem) meta.push(['GPU memory, whole device', `${top.mem.used} MiB used of ${top.mem.total} MiB (during the speed test at ${top.res} px)`]);
  const assets = [...new Set(run.rows.map((r) => r.asset))];
  if (assets.length) {
    const per = assets.map((a) => {
      const n = new Set(run.rows.filter((r) => r.asset === a && r.res === run.topRes).map((r) => r.view)).size;
      return `${a} (${splitLabel(run.splits[a])}, ${n} views)`;
    });
    meta.push(['Assets', per.join('; ')]);
    meta.push(['Views measured', `${run.rows.length} (every view of each asset, at every resolution)`]);
  }
  L.push(table(['Property', 'Value'], meta));

  // ---- highlights
  const cap = sceneCapacity(run);
  const cardsList = [
    { value: Number.isFinite(top.fps) ? String(Math.round(top.fps)) : '–', label: 'Throughput (FPS)', sub: `${top.res} px, pipelined` },
    { value: top.gpu ? `${num(top.gpu.p50, 3)} ms` : '–', label: 'GPU frame time, p50', sub: top.gpu ? `p99 ${num(top.gpu.p99, 3)} ms` : '' },
    { value: top.latency ? `${num(top.latency.p50, 3)} ms` : '–', label: 'One-frame latency, p50', sub: top.latency ? `p99 ${num(top.latency.p99, 3)} ms` : '' },
  ];
  if (top.mem) cardsList.push({ value: `${top.mem.used} MiB`, label: 'GPU memory in use', sub: `of ${top.mem.total} MiB` });
  if (run.hasQuality) {
    const q = top.quality;
    if (q.line_f1_2) cardsList.push({ value: num(q.line_f1_2.mean, 3), label: 'Line F1, 2 px', sub: `sd ${num(q.line_f1_2.sd, 3)}` });
    if (q.line_chamfer) cardsList.push({ value: `${num(q.line_chamfer.mean, 2)} px`, label: 'Chamfer distance (lower is better)', sub: `sd ${num(q.line_chamfer.sd, 2)}` });
    if (q.psnr) cardsList.push({ value: `${num(q.psnr.mean, 2)} dB`, label: 'PSNR, composited', sub: `sd ${num(q.psnr.sd, 2)}` });
    if (q.ssim) cardsList.push({ value: num(q.ssim.mean, 3), label: 'SSIM', sub: `sd ${num(q.ssim.sd, 3)}` });
    if (q.lpips) cardsList.push({ value: num(q.lpips.mean, 3), label: 'LPIPS (lower is better)', sub: `sd ${num(q.lpips.sd, 3)}` });
    if (q.normal_deg) cardsList.push({ value: `${num(q.normal_deg.mean, 1)}°`, label: 'Mean normal error', sub: `median ${q.normal_med ? num(q.normal_med.mean, 1) + '°' : '–'}` });
  }
  if (cap.all !== undefined) cardsList.push({ value: String(cap.all), label: 'Objects at 16.7 ms, all bands', sub: 'p95, every sprite re-rendered' });
  L.push('', '## Highlights', '', cards(cardsList), '');
  L.push(`<p class="bench-foot">Quality and speed at ${top.res} px${multi ? ' (the largest resolution of this run)' : ''}. Quality is the mean over every measured view of the benchmarked assets.</p>`);

  // ---- quality
  if (run.hasQuality) {
    L.push('', '## Quality', '');
    L.push(`Mean ± standard deviation over every measured view, for each benchmarked resolution. Arrows show which direction is better. Definitions: [metric reference](${up}03-metrics.md).`, '');
    const head = ['Metric', 'Better', ...resList.map((r) => `${r} px`)];
    const rows = [];
    let lastGrp = '';
    for (const q of Q) {
      if (!run.sections.some((s) => s.quality[q.key])) continue;
      const g = q.grp !== lastGrp ? `**${q.grp}** · ` : '';
      lastGrp = q.grp;
      rows.push([`${g}${q.name}${q.unit ? ` (${q.unit})` : ''}`, DIR[q.dir], ...run.sections.map((s) => fq(q, s.quality[q.key]))]);
    }
    L.push(table(head, rows, ['l', 'l', ...resList.map(() => 'r')]));
    if (run.curves) L.push('', '> [!NOTE]', '> The model draws outlines, so its drawn lines are compared with the drawn original on a 384 px canvas; distances are in pixels of a 256 px canvas. Fu7 / Fu8 are scored against the original curves and Fu9 against the mask outline, so their numbers are not comparable with each other.');
    else if (!run.sections.some((s) => s.quality.lpips)) L.push('', '> [!TIP]', '> LPIPS is missing from this run: it needs `pip install lpips` in the Python environment the engine uses.');
    if (!run.curves) L.push('', '> [!NOTE]', '> Depth comes from the network when the engine has a depth output, otherwise from the warp. The sd column is the spread over views, not a confidence interval.');

    if (multi) {
      L.push('', '### Quality across resolutions', '');
      for (const [key, caption, yFrom0] of [['psnr', 'PSNR, composited (dB) by target resolution', false], ['ssim', 'SSIM by target resolution', false], ['lpips', 'LPIPS by target resolution', true], ['normal_deg', 'Mean normal error (°) by target resolution', true], ['line_f1_2', 'Line F1 (2 px) by target resolution', true]]) {
        const pts = run.sections.filter((s) => s.quality[key]).map((s) => ({ x: s.res, y: s.quality[key].mean }));
        if (pts.length > 1) L.push(lineChart([{ name: QBY[key].name, points: pts }], { caption, xLabel: 'target resolution (px)', xTicks: resList, yFrom0, legend: false }), '');
      }
    }

    // ---- per asset
    const byRes = groupBy(run.rows, (r) => r.res);
    L.push('', '## Held-out versus trained assets', '');
    L.push('The full benchmark measures one held-out (VAL) asset and one asset the model was trained on, so the gap between them shows how well the model generalises. Each view is rendered with itself held out of its own sources.', '');
    const resOrder = [...resList].sort((a, b) => b - a);
    for (const res of resOrder) {
      const rowsAtRes = byRes.get(res) || [];
      const perAsset = [...groupBy(rowsAtRes, (r) => r.asset)].map(([asset, rs]) => ({ asset, split: run.splits[asset], n: rs.length, st: metricStats(rs) }));
      perAsset.sort((a, b) => Number(isVal(b.split)) - Number(isVal(a.split)) || a.asset.localeCompare(b.asset));
      if (!perAsset.length) continue;
      const pair = perAsset.length === 2 && isVal(perAsset[0].split) !== isVal(perAsset[1].split);
      const head = ['Metric', ...perAsset.map((a) => `${a.asset} · ${splitLabel(a.split)} · ${a.n} views`), ...(pair ? ['Held-out − trained'] : [])];
      const rows = Q.filter((q) => perAsset.some((a) => a.st[q.key])).map((q) => [
        `${q.name}${q.unit ? ` (${q.unit})` : ''}`,
        ...perAsset.map((a) => fq(q, a.st[q.key])),
        ...(pair ? [perAsset[0].st[q.key] && perAsset[1].st[q.key] ? num(perAsset[0].st[q.key].mean - perAsset[1].st[q.key].mean, q.dec) : '–'] : []),
      ]);
      const tbl = table(head, rows, ['l', ...perAsset.map(() => 'r'), ...(pair ? ['r'] : [])]);
      if (res === run.topRes) L.push(`### At ${res} px`, '', tbl, '');
      else L.push(`<details>`, `<summary>At ${res} px</summary>`, '', tbl, '', `</details>`, '');
    }

    // ---- per view
    L.push('## Quality per view', '');
    L.push(`How the metric moves across the views of each asset at ${run.topRes} px (x is the dataset view id). A wide spread usually means some camera angles are much harder than others.`, '');
    const topRows = run.rows.filter((r) => r.res === run.topRes);
    const assetNames = [...new Set(topRows.map((r) => r.asset))];
    for (const [key, caption, yFrom0] of [['psnr', 'PSNR, composited (dB) per view', false], ['ssim', 'SSIM per view', false], ['lpips', 'LPIPS per view (lower is better)', true], ['normal_deg', 'Mean normal error (°) per view (lower is better)', true], ['line_f1_2', 'Line F1 (2 px) per view', true], ['line_chamfer', 'Chamfer distance (px) per view (lower is better)', true]]) {
      const series = assetNames.map((a, i) => ({
        name: `${a} (${splitLabel(run.splits[a])})`,
        color: isVal(run.splits[a]) ? '#2563eb' : '#16a34a',
        points: topRows.filter((r) => r.asset === a).map((r) => ({ x: r.view, y: r.m[key] })),
      }));
      if (series.some((s) => finite(s.points.map((p) => p.y)).length > 1)) L.push(lineChart(series, { caption, xLabel: 'dataset view id', yFrom0 }), '');
    }
  } else {
    L.push('', '## Quality', '');
    L.push('> [!NOTE]', '> This run of an outline model was recorded before line metrics existed, so it has performance numbers only. Re-run the full benchmark to add quality and visuals.');
  }

  // ---- performance
  L.push('', '## Performance', '');
  L.push(`Measured on the first view of the first asset at each resolution, as one RGB tile, after 30 warm-up frames. Details: [methodology](${up}02-methodology.md).`, '');
  if (multi) {
    const fpsPts = run.sections.filter((s) => Number.isFinite(s.fps)).map((s) => ({ x: s.res, y: s.fps }));
    const gpuPts = run.sections.filter((s) => s.gpu).map((s) => ({ x: s.res, y: s.gpu.p50 }));
    if (fpsPts.length > 1) L.push(lineChart([{ name: 'Throughput', points: fpsPts }], { caption: 'Throughput (FPS) by target resolution', xLabel: 'target resolution (px)', xTicks: resList, legend: false, fmt: (v) => num(v, 0) }), '');
    if (gpuPts.length > 1) L.push(lineChart([{ name: 'GPU frame time p50', points: gpuPts }], { caption: 'GPU frame time, p50 (ms) by target resolution', xLabel: 'target resolution (px)', xTicks: resList, legend: false }), '');
    L.push(table(['Resolution', 'FPS', 'GPU mean (ms)', 'GPU p50', 'GPU p95', 'GPU p99', 'Latency p50 (ms)', 'GPU memory used'],
      run.sections.map((s) => [`${s.res} px`, Number.isFinite(s.fps) ? Math.round(s.fps) : '–', s.gpu ? num(s.gpu.mean) : '–', s.gpu ? num(s.gpu.p50) : '–', s.gpu ? num(s.gpu.p95) : '–', s.gpu ? num(s.gpu.p99) : '–', s.latency ? num(s.latency.p50) : '–', s.mem ? `${s.mem.used} MiB` : '–']),
      ['l', 'r', 'r', 'r', 'r', 'r', 'r', 'r']), '');
  }
  for (const s of [...run.sections].sort((a, b) => b.res - a.res)) {
    L.push(`### Performance at ${s.res} px`, '');
    const dist = [['Frame time, wall (ms)', s.wall], ['Frame time, GPU (ms)', s.gpu], ['Latency, one frame (ms)', s.latency]].filter(([, d]) => d);
    if (dist.length) {
      L.push(groupedBars(dist.map(([k, d]) => ({ label: k.replace(/ \(ms\)$/, ''), values: [d.mean, d.p50, d.p95, d.p99] })), ['mean', 'p50', 'p95', 'p99'], { caption: `Frame time distribution at ${s.res} px (ms)`, unit: 'ms' }), '');
      L.push(table(['Timing (ms)', 'mean', 'p50', 'p95', 'p99'], dist.map(([k, d]) => [k.replace(/ \(ms\)$/, ''), num(d.mean), num(d.p50), num(d.p95), num(d.p99)]), ['l', 'r', 'r', 'r', 'r']), '');
    }
    if (s.stages.length) {
      const total = s.stages.reduce((a, b) => a + b.ms, 0);
      L.push(hbarChart(s.stages.map((st, i) => ({ label: st.name, value: st.ms, color: PALETTE[i % PALETTE.length], note: `${num((st.ms / total) * 100, 1)}%` })), { caption: `GPU time per stage at ${s.res} px (ms, share of the stage total)`, fmt: (v) => num(v, 3) }), '');
      L.push(table(['Stage', 'GPU time (ms)', 'Share'], [...s.stages.map((st) => [st.name, num(st.ms), `${num((st.ms / total) * 100, 1)}%`]), ['**Sum of stages**', `**${num(total)}**`, '100%']], ['l', 'r', 'r']), '');
      L.push('<p class="bench-foot">Stages are profiled in a separate 100-frame pass, so their sum can differ from the pipelined frame time above.</p>', '');
    }
    const rest = [];
    if (Number.isFinite(s.fps)) rest.push(['Throughput (FPS)', String(Math.round(s.fps))]);
    if (s.mem) rest.push(['GPU memory, whole device (used / total)', `${s.mem.used} MiB / ${s.mem.total} MiB`]);
    if (s.gpuName) rest.push(['GPU', s.gpuName]);
    if (s.trt) rest.push(['TensorRT', s.trt]);
    if (rest.length) L.push(table(['Measurement', 'Value'], rest), '');
  }

  // ---- scene stress test
  if (run.scene.length) {
    L.push('## Scene stress test', '');
    L.push(`How many neural-impostor objects the scene renderer can draw inside the 16.7 ms frame budget (60 FPS), per distance band, in the worst case where every object needs a new network pass every frame. Details: [methodology](${up}02-methodology.md#scene-stress-test).`, '');
    const bands = BAND_ORDER.filter((b) => run.scene.some((r) => r.band === b));
    const limit = Number.isFinite(run.scene[0].limit_ms) ? run.scene[0].limit_ms : LIMIT_FALLBACK_MS;
    L.push(cards(bands.map((b) => ({ value: String(cap[b] ?? 0), label: `${b === 'all' ? 'All bands together' : `${b[0].toUpperCase()}${b.slice(1)} band`}`, sub: 'objects within budget' }))), '');
    L.push(lineChart(bands.map((b) => ({ name: b === 'all' ? 'all bands' : b, color: BAND_COLOR[b], points: run.scene.filter((r) => r.band === b).map((r) => ({ x: r.drawn, y: r.moving_p95_ms })) })), {
      caption: `Moving scene: p95 frame time (ms) against objects drawn, dashed line is the ${limit} ms budget`, xLabel: 'objects drawn (log scale)', yLabel: 'p95 frame time (ms)', xLog: true, hlines: [{ y: limit, label: `${limit} ms budget`, color: '#dc2626' }],
    }), '');
    L.push(lineChart(bands.map((b) => ({ name: b === 'all' ? 'all bands' : b, color: BAND_COLOR[b], points: run.scene.filter((r) => r.band === b).map((r) => ({ x: r.drawn, y: r.static_mean_ms })) })), {
      caption: 'Static scene (nothing moving, cached sprites): mean frame time (ms) against objects drawn', xLabel: 'objects drawn (log scale)', yLabel: 'mean frame time (ms)', xLog: true,
    }), '');
    L.push(table(['Band', 'Requested', 'Placed', 'Drawn', 'Moving mean (ms)', 'Moving p95 (ms)', 'Static mean (ms)', `Within ${limit} ms`],
      run.scene.map((r) => [r.band, r.requested, r.placed, r.drawn, num(r.moving_mean_ms), num(r.moving_p95_ms), num(r.static_mean_ms), r.moving_p95_ms <= (Number.isFinite(r.limit_ms) ? r.limit_ms : limit) ? '✅' : '❌']),
      ['l', 'r', 'r', 'r', 'r', 'r', 'r', 'c']), '');
    L.push('<p class="bench-foot">A band stops growing once its p95 passes twice the budget or fewer than half the requested objects fit, which is why the bands end at different counts. Placed is how many objects fit in that band; drawn is how many were visible and rendered.</p>', '');
    const sv = run.report.sceneVideo;
    if (sv && has(sv)) L.push('**Scene load, one second per load level** (still image of each step, labelled with objects drawn and p95):', '', `<video src="${data(sv)}" controls loop muted preload="metadata"></video>`, '');
  }

  // ---- visuals
  const blocks = run.report.blocks;
  if (blocks.length) {
    L.push('## Visual results', '');
    if (run.curves) {
      L.push(`Sheets and videos are at ${run.topRes} px model resolution. Every sheet has four canvases drawn by the engine: **original**, **model**, **compare** (original in green under the model in white) and **error**. Views are picked by line F1 at 2 px: **best**, **median** and **worst** of the asset.`, '');
    } else {
    L.push(`Sheets and videos exist only at each asset's largest resolution (${run.topRes} px); the metrics above cover all of them. Every sheet has three columns, **ground truth**, **model** and **error**, and four rows:`, '');
    L.push(table(['Row', 'Model column', 'Error column'], [
      ['Colour', 'Composited prediction over the background', 'Mean absolute RGB difference, ×4, black → red → yellow → white'],
      ['Normals', 'Predicted normals inside the predicted alpha', 'Angle to the ground-truth normal, 0–45°'],
      ['Depth', 'Predicted depth, grey scale of the ground-truth range', 'Absolute depth difference, 0–25% of the range, ×4'],
      ['Alpha', 'Predicted alpha', 'Absolute alpha difference, ×2'],
    ]), '');
    L.push('Views are picked by mean colour error: **best**, **median** and **worst** of the asset.', '');
    }
    for (const b of blocks) {
      L.push(`### ${b.asset} · ${splitLabel(b.split)} · ${b.res} px`, '');
      for (const p of b.picks) {
        if (!has(p.img)) continue;
        L.push(`**${p.kind[0].toUpperCase()}${p.kind.slice(1)}**, view ${p.view}`, '', `![${b.asset} ${p.kind} view ${p.view}](${data(p.img)})`, '');
      }
      if (b.video && has(b.video) && b.video.endsWith('.mp4')) L.push(`**Video across all ${new Set(run.rows.filter((r) => r.asset === b.asset && r.res === b.res).map((r) => r.view)).size || ''} views** (the sheet for every view, 12 frames per second):`, '', `<video src="${data(b.video)}" controls loop muted preload="metadata"></video>`, '');
      for (const c of b.compares) {
        if (!has(c.img)) continue;
        L.push(`**Against ${c.name}** (same asset, same views, the newest export of that other model):`, '', `![${b.asset} against ${c.name}](${data(c.img)})`, '');
        if (c.video && has(c.video) && c.video.endsWith('.mp4')) L.push(`<video src="${data(c.video)}" controls loop muted preload="metadata"></video>`, '');
      }
    }
  }

  // ---- files
  L.push('## Raw data', '');
  const files = [];
  if (run.csvName && has(run.csvName)) files.push(`- [${run.csvName}](${data(run.csvName)}): one line per measured view, every metric`);
  if (has(run.summaryName)) files.push(`- [${run.summaryName}](${data(run.summaryName)}): the summary the engine writes (means, sd, timings)`);
  if (has('scene.csv')) files.push(`- [scene.csv](${data('scene.csv')}): scene stress test measurements`);
  L.push(files.join('\n'), '');
  L.push('> [!TIP]', `> To refresh this page, run **Full benchmark** in the engine's Benchmark window (or **Full benchmark: all latest models**), then rebuild the site with \`node scripts/build-site.mjs\` or push the new \`${BENCH_ROOT}\` folder: the Pages workflow rebuilds it.`);
  return L.join('\n');
}

// ------------------------------------------------------------------ all runs page
function headline(run) {
  const s = run.sections.find((x) => x.res === run.topRes);
  const cap = sceneCapacity(run);
  return { s, cap };
}

function renderAllRuns(runs, rel, defaultRun = runs[0]) {
  const L = ['# All benchmark runs', '', '<p class="lead">Every full benchmark found in the repository, newest first.</p>', ''];
  L.push('> [!NOTE]', `> Generated from \`${BENCH_ROOT}\`. Quality and speed are taken at each run's largest resolution. Outline models (Fu7, Fu8, Fu9) are scored with line metrics instead of image metrics.`, '');
  L.push('## Comparison', '');
  const rows = runs.map((r, i) => {
    const { s, cap } = headline(r);
    const q = s.quality;
    const link = r === defaultRun ? '[Latest](latest.md)' : `[${r.folder}](${rel(r)})`;
    return [`${link}${r === defaultRun ? ` (${r.folder})` : ''}`, `${r.info.arch || '–'} · step ${r.info.step || '?'}`, fmtDate(r.finished), r.sections.map((x) => x.res).join(', '), Number.isFinite(s.fps) ? Math.round(s.fps) : '–', s.gpu ? num(s.gpu.p50) : '–',
      q.psnr ? num(q.psnr.mean, 2) : '–', q.ssim ? num(q.ssim.mean, 3) : '–', q.lpips ? num(q.lpips.mean, 3) : '–', q.normal_deg ? num(q.normal_deg.mean, 1) : '–', cap.all !== undefined ? cap.all : '–'];
  });
  L.push(table(['Run', 'Model', 'Finished', 'Resolutions (px)', 'FPS', 'GPU p50 (ms)', 'PSNR (dB)', 'SSIM', 'LPIPS', 'Normal err (°)', 'Scene objects @16.7 ms'], rows, ['l', 'l', 'l', 'l', 'r', 'r', 'r', 'r', 'r', 'r', 'r']), '');
  const label = (r) => `${r.folder} @ ${r.topRes}px`;
  const fps = runs.map((r, i) => ({ label: label(r), value: headline(r).s.fps, color: PALETTE[i % PALETTE.length] })).filter((x) => Number.isFinite(x.value));
  if (fps.length) L.push('## Speed', '', hbarChart(fps, { caption: 'Throughput (FPS), higher is better', fmt: (v) => String(Math.round(v)), labelW: 230 }), '');
  const gpu = runs.map((r, i) => ({ label: label(r), value: headline(r).s.gpu?.p50, color: PALETTE[i % PALETTE.length] })).filter((x) => Number.isFinite(x.value));
  if (gpu.length) L.push(hbarChart(gpu, { caption: 'GPU frame time, p50 (ms), lower is better', labelW: 230 }), '');
  const withQ = runs.filter((r) => headline(r).s.quality.psnr);
  if (withQ.length) {
    L.push('## Quality', '');
    L.push(hbarChart(withQ.map((r, i) => ({ label: label(r), value: headline(r).s.quality.psnr.mean, color: PALETTE[i % PALETTE.length] })), { caption: 'PSNR, composited (dB), higher is better', fmt: (v) => num(v, 2), labelW: 230 }), '');
    const lp = withQ.filter((r) => headline(r).s.quality.lpips);
    if (lp.length) L.push(hbarChart(lp.map((r, i) => ({ label: label(r), value: headline(r).s.quality.lpips.mean, color: PALETTE[i % PALETTE.length] })), { caption: 'LPIPS, lower is better', fmt: (v) => num(v, 3), labelW: 230 }), '');
  }
  const outline = runs.filter((r) => headline(r).s.quality.line_f1_2);
  if (outline.length) {
    L.push('## Outline models', '');
    L.push(table(['Run', 'Model', 'Line F1, 1 px', 'Line F1, 2 px', 'Chamfer (px)', 'Hausdorff 95% (px)'],
      outline.map((r) => {
        const q = headline(r).s.quality;
        return [r.folder, r.info.arch || '–', ...['line_f1_1', 'line_f1_2', 'line_chamfer', 'line_hd95'].map((k) => (q[k] ? num(q[k].mean, 3) : '–'))];
      }), ['l', 'l', 'r', 'r', 'r', 'r']), '');
    L.push('<p class="bench-foot">Fu9 is scored against the mask outline and Fu7 / Fu8 against the original curves, so compare only within the same kind.</p>', '');
  }
  return L.join('\n');
}

// the model the latest page opens on: the co1 model (co1, co1impostor, ... but not co10+), else the newest run
const DEFAULT_MODEL = /^co1(?!\d)/;
function pickDefaultRun(runs) {
  return runs.find((r) => DEFAULT_MODEL.test(r.family)) || runs[0];
}

const modelLabel = (r) => `${r.family}${r.info.arch ? ` · ${r.info.arch}` : ''}`;

/**
 * The latest page: a model selector at the very top, then one panel per model (newest run of each).
 * `runs` is ordered with the default model first. The site viewer (site/assets/app.js) shows the selected panel and hides the rest.
 * Markdown is kept outside the one-line HTML blocks, separated by blank lines, so it still renders.
 */
function renderLatest(runs, copiedBy) {
  const L = ['# Latest benchmark results', ''];
  const opts = runs.map((r, i) => `<option value="${esc(r.slug)}"${i === 0 ? ' selected' : ''}>${esc(modelLabel(r))}</option>`).join('');
  L.push(`<div class="bench-picker"><label>Model <select class="bench-model-select" data-bench-select aria-label="Model">${opts}</select></label></div>`, '');
  runs.forEach((r, i) => {
    L.push(`<div class="bench-model-panel" data-model="${esc(r.slug)}"${i ? ' hidden' : ''}>`, '', renderRun(r, copiedBy.get(r.slug), { latest: true, panel: true }), '', '</div>', '');
  });
  return L.join('\n');
}

function renderEmpty() {
  return ['# Latest benchmark results', '',
    '> [!NOTE]', `> No full benchmark of a properly named checkpoint (like co1impostor_s50k_a60_r2.pt or fu8_s50k_a60_r2.pt) was found in \`${BENCH_ROOT}\` when this site was built.`, '',
    'Open the engine (`cargo run --release -- gui` in `impostor_trt`), load a model, open **Benchmark** and press **Full benchmark**. Then rebuild the site (`node scripts/build-site.mjs`) or push the new results folder: this page fills itself in.', '',
    'See the [overview](01-overview.md) for what the full benchmark measures.'].join('\n');
}

// ------------------------------------------------------------------ assets
async function copyRunAssets(run, root, outDir) {
  const dest = path.join(outDir, ...PAGE_DIR.split('/'), 'data', run.slug);
  const copied = new Set();
  const take = async (rel) => {
    if (!rel || rel.includes('..') || path.isAbsolute(rel)) return;
    try {
      await fs.mkdir(path.dirname(path.join(dest, rel)), { recursive: true });
      await fs.copyFile(path.join(run.dir, rel), path.join(dest, rel));
      copied.add(rel);
    } catch { /* missing file: the page just leaves it out */ }
  };
  await take(run.summaryName);
  if (run.csvName) await take(run.csvName);
  if (run.hasScene) await take('scene.csv');
  for (const b of run.report.blocks) {
    for (const p of b.picks) await take(p.img);
    if (b.video) await take(b.video);
    for (const c of b.compares) { await take(c.img); await take(c.video); }
  }
  if (run.report.sceneVideo) await take(run.report.sceneVideo);
  return copied;
}

// ------------------------------------------------------------------ entry point
export async function addBenchmarks({ root, outDir, nav, mdFiles }) {
  const runs = await discoverRuns(root);
  let group = nav.find((g) => g.type === 'group' && g.path === PAGE_DIR);
  if (!group) {
    group = { type: 'group', title: 'Benchmarks', path: PAGE_DIR, order: 13.5, items: [] };
    nav.push(group);
  }
  const pagesDir = path.join(outDir, ...PAGE_DIR.split('/'));
  await fs.mkdir(path.join(pagesDir, 'runs'), { recursive: true });

  const add = async (relFile, slug, title, description, order, text, into) => {
    const rel = `${PAGE_DIR}/${relFile}`;
    const fm = `---\ntitle: ${title}\ndescription: ${description}\n---\n\n`;
    await fs.mkdir(path.dirname(path.join(outDir, ...rel.split('/'))), { recursive: true });
    await fs.writeFile(path.join(outDir, ...rel.split('/')), fm + text);
    mdFiles.push({ rel, text });
    into.push({ type: 'doc', title, slug, path: rel, description, order, generated: true });
  };

  const generated = [];
  const older = [];
  if (!runs.length) {
    await add('latest.md', 'benchmarks/latest', 'Latest results', 'No full benchmark has been run yet.', 4, renderEmpty(), generated);
  } else {
    const relFor = (r) => `runs/${r.slug}.md`;
    const defaultRun = pickDefaultRun(runs);
    const copiedBy = new Map();
    for (const r of runs) copiedBy.set(r.slug, await copyRunAssets(r, root, outDir));
    const descOf = (r) => `${r.info.arch || 'Model'}, step ${r.info.step || '?'}, ${fmtDate(r.finished)}`;
    // the latest page holds the newest run of every model behind a selector; the co1 model comes first and is selected
    const ordered = [defaultRun, ...runs.filter((r) => r !== defaultRun)];
    await add('latest.md', 'benchmarks/latest', 'Latest results', descOf(defaultRun), 4, renderLatest(ordered, copiedBy), generated);
    for (let i = 0; i < runs.length; i++) {
      const r = runs[i];
      if (r === defaultRun) continue;
      await add(relFor(r), `benchmarks/runs/${r.slug}`, r.folder, descOf(r), 100 - i, renderRun(r, copiedBy.get(r.slug), { latest: false }), older);
    }
    await add('all-runs.md', 'benchmarks/all-runs', 'All runs', `${runs.length} full benchmark run${runs.length === 1 ? '' : 's'} side by side`, 5, renderAllRuns(runs, relFor, defaultRun), generated);
  }

  group.items.push(...generated);
  if (older.length) group.items.push({ type: 'group', title: 'Earlier runs', path: `${PAGE_DIR}/runs`, order: 6, items: older });
  group.items.sort((a, b) => (a.order ?? 1000) - (b.order ?? 1000) || a.title.localeCompare(b.title, undefined, { numeric: true, sensitivity: 'base' }));
  console.log(`  benchmarks: ${runs.length} full run${runs.length === 1 ? '' : 's'}${runs.length ? `, latest ${pickDefaultRun(runs).folder}` : ''}`);
}
