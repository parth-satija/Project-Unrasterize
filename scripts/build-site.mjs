#!/usr/bin/env node
/**
 * Builds the static documentation site into ./_site
 *
 *   node scripts/build-site.mjs
 *
 * What it does:
 *   1. copies site/            -> _site/            (the viewer: index.html + assets)
 *   2. copies docs/            -> _site/docs/       (markdown, images, GIFs, ...)
 *   3. copies README.md        -> _site/README.md
 *   4. copies local media referenced by README.md / docs (e.g. plots/foo.png)
 *   5. scans docs/ and writes _site/docs-manifest.json (folders become categories)
 *   6. generates the Benchmarks result pages from impostor_trt/bench_results (scripts/benchmarks.mjs)
 *
 * No dependencies, Node 18+.
 */
import { promises as fs } from 'node:fs';
import path from 'node:path';
import { fileURLToPath } from 'node:url';
import { addBenchmarks } from './benchmarks.mjs';

const ROOT = path.resolve(path.dirname(fileURLToPath(import.meta.url)), '..');
const SITE_DIR = path.join(ROOT, 'site');
const DOCS_DIR = path.join(ROOT, 'docs');
const README = path.join(ROOT, 'README.md');
const OUT_DIR = path.join(ROOT, '_site');

const MEDIA_EXT = /\.(png|jpe?g|gif|webp|svg|avif|mp4|webm|mov|pdf)$/i;
const MD_EXT = /\.(md|markdown)$/i;
const MAX_ASSET_BYTES = 25 * 1024 * 1024;

const stat = (p) => fs.stat(p).catch(() => null);
const posix = (p) => p.split(path.sep).join('/');

// ---------------------------------------------------------------- helpers
function prettify(stem) {
  const s = stem.replace(/^\d+[-_.\s]+/, '').replace(/[-_]+/g, ' ').trim();
  return s.replace(/\b\w/g, (c) => c.toUpperCase());
}

function prefixNumber(name) {
  const m = name.match(/^(\d+)[-_.\s]+/);
  return m ? parseInt(m[1], 10) : null;
}

function parseFrontmatter(src) {
  const m = src.match(/^\uFEFF?---\r?\n([\s\S]*?)\r?\n---[ \t]*(?:\r?\n|$)/);
  if (!m) return { data: {}, body: src };
  const data = {};
  for (const line of m[1].split(/\r?\n/)) {
    const kv = line.match(/^([A-Za-z0-9_-]+)\s*:\s*(.*)$/);
    if (!kv) continue;
    let v = kv[2].trim();
    if ((v.startsWith('"') && v.endsWith('"')) || (v.startsWith("'") && v.endsWith("'"))) v = v.slice(1, -1);
    data[kv[1].toLowerCase()] = v;
  }
  return { data, body: src.slice(m[0].length) };
}

function firstHeading(body) {
  let fence = false;
  for (const line of body.split(/\r?\n/)) {
    if (/^\s*(```|~~~)/.test(line)) { fence = !fence; continue; }
    if (fence) continue;
    const m = line.match(/^#\s+(.+?)\s*#*\s*$/);
    if (m) {
      return m[1].replace(/\[([^\]]+)\]\([^)]*\)/g, '$1').replace(/[`*_]/g, '').trim();
    }
  }
  return null;
}

const cleanSeg = (s) => s.replace(/^\d+[-_.\s]+/, '').replace(/[#?%\s]+/g, '-');

function slugFor(relFromDocs) {
  const segs = relFromDocs.replace(MD_EXT, '').split('/').map(cleanSeg);
  const last = segs[segs.length - 1].toLowerCase();
  if (segs.length > 1 && (last === 'index' || last === 'readme')) segs.pop();
  return segs.join('/');
}

const byOrder = (a, b) =>
  (a.order ?? 1000) - (b.order ?? 1000) ||
  a.title.localeCompare(b.title, undefined, { numeric: true, sensitivity: 'base' });

const isExternal = (ref) => /^[a-z][a-z0-9+.-]*:/i.test(ref) || ref.startsWith('//');

// ------------------------------------------------------- docs tree -> nav
const usedSlugs = new Set();
const mdFiles = []; // { rel, text } for asset scanning

async function walk(dir, relDir, folderName) {
  const entries = (await fs.readdir(dir, { withFileTypes: true }))
    .filter((e) => !e.name.startsWith('.') && !e.name.startsWith('_'));

  let meta = {};
  try { meta = JSON.parse(await fs.readFile(path.join(dir, '_category.json'), 'utf8')); } catch { /* optional */ }

  const items = [];
  for (const e of entries) {
    const rel = `${relDir}/${e.name}`;
    if (e.isDirectory()) {
      const g = await walk(path.join(dir, e.name), rel, e.name);
      if (g.items.length) items.push(g);
      continue;
    }
    if (!MD_EXT.test(e.name)) continue;

    const text = await fs.readFile(path.join(dir, e.name), 'utf8');
    mdFiles.push({ rel, text });
    const { data, body } = parseFrontmatter(text);
    if (String(data.draft).toLowerCase() === 'true') continue;

    const stem = e.name.replace(MD_EXT, '');
    const isIndex = /^(index|readme)$/i.test(stem) && relDir !== 'docs';
    const fallbackTitle = isIndex ? (meta.label || prettify(folderName)) : prettify(stem);
    const fmOrder = data.order !== undefined && data.order !== '' ? parseFloat(data.order) : NaN;

    let slug = slugFor(rel.slice('docs/'.length));
    let n = 2;
    while (usedSlugs.has(slug)) slug = `${slugFor(rel.slice('docs/'.length))}-${n++}`;
    usedSlugs.add(slug);

    items.push({
      type: 'doc',
      title: data.title || firstHeading(body) || fallbackTitle,
      slug,
      path: rel,
      description: data.description || '',
      order: Number.isFinite(fmOrder) ? fmOrder : isIndex ? -1 : prefixNumber(e.name),
    });
  }

  items.sort(byOrder);
  const metaOrder = Number.isFinite(parseFloat(meta.order)) ? parseFloat(meta.order) : null;
  return {
    type: 'group',
    title: meta.label || prettify(folderName),
    path: relDir,
    order: metaOrder ?? prefixNumber(folderName),
    items,
  };
}

// ---------------------------------------------------- referenced local media
function referencedRefs(md) {
  const refs = new Set();
  for (const m of md.matchAll(/!?\[[^\]]*\]\(\s*<?([^)\s>]+)>?(?:\s+["'][^"']*["'])?\s*\)/g)) refs.add(m[1]);
  for (const m of md.matchAll(/\b(?:src|poster|href)\s*=\s*["']([^"']+)["']/gi)) refs.add(m[1]);
  return refs;
}

async function collectExtraAssets(mdRel, text, assets) {
  const dir = path.posix.dirname(mdRel);
  for (const raw of referencedRefs(text)) {
    if (isExternal(raw) || raw.startsWith('#')) continue;
    let p = raw.split('#')[0].split('?')[0];
    try { p = decodeURIComponent(p); } catch { /* keep */ }
    if (!MEDIA_EXT.test(p)) continue;

    const parts = p.startsWith('/') ? [] : dir === '.' ? [] : dir.split('/');
    for (const seg of p.split('/')) {
      if (!seg || seg === '.') continue;
      if (seg === '..') parts.pop(); else parts.push(seg);
    }
    const rel = parts.join('/');
    if (!rel || rel.startsWith('docs/') || /(^|\/)(node_modules|\.git|\.venv|venv)(\/|$)/.test(rel)) continue;

    const abs = path.join(ROOT, ...parts);
    if (!abs.startsWith(ROOT)) continue;
    const st = await stat(abs);
    if (!st || !st.isFile() || st.size > MAX_ASSET_BYTES) continue;

    await fs.mkdir(path.dirname(path.join(OUT_DIR, ...parts)), { recursive: true });
    await fs.copyFile(abs, path.join(OUT_DIR, ...parts));
    assets.add(rel);
  }
}

// ------------------------------------------- markdown living outside docs/
// site/external-docs.json lists files to show as pages. They are read at build
// time, so the originals stay the single source of truth.
function rebaseLinks(md, fromDir, toDir) {
  let fence = false;
  return md.split(/\r?\n/).map((line) => {
    if (/^\s*(```|~~~)/.test(line)) { fence = !fence; return line; }
    if (fence) return line;
    return line.replace(/(\]\(\s*<?)([^)\s>]+)/g, (all, open, ref) => {
      if (isExternal(ref) || ref.startsWith('#') || ref.startsWith('/')) return all;
      const i = ref.indexOf('#');
      const file = i >= 0 ? ref.slice(0, i) : ref;
      const hash = i >= 0 ? ref.slice(i) : '';
      return open + path.posix.relative(toDir, path.posix.join(fromDir, file)) + hash;
    });
  }).join('\n');
}

async function addExternalDocs(nav) {
  let groups = [];
  try {
    groups = JSON.parse(await fs.readFile(path.join(SITE_DIR, 'external-docs.json'), 'utf8'));
  } catch (err) {
    if (err.code !== 'ENOENT') throw err;
  }
  for (const g of groups) {
    const dir = `docs/${g.dir}`;
    const items = [];
    for (const p of g.pages) {
      const raw = await fs.readFile(path.join(ROOT, p.source), 'utf8').catch(() => null);
      if (raw === null) { console.warn(`  skipped missing file: ${p.source}`); continue; }
      const rel = `${dir}/${p.slug}.md`;
      const text = rebaseLinks(raw, path.posix.dirname(p.source), dir);
      await fs.mkdir(path.join(OUT_DIR, dir), { recursive: true });
      await fs.writeFile(path.join(OUT_DIR, rel), text);
      mdFiles.push({ rel, text });
      items.push({ type: 'doc', title: p.title, slug: `${g.dir}/${p.slug}`, path: rel, source: p.source, description: '' });
    }
    if (items.length) nav.push({ type: 'group', title: g.label, path: dir, items });
  }
}

// -------------------------------------------------------------------- main
async function main() {
  if (!(await stat(SITE_DIR))) throw new Error('Missing ./site (the viewer sources).');

  await fs.rm(OUT_DIR, { recursive: true, force: true });
  await fs.mkdir(OUT_DIR, { recursive: true });
  await fs.cp(SITE_DIR, OUT_DIR, { recursive: true });

  // config
  let config = {};
  try { config = JSON.parse(await fs.readFile(path.join(SITE_DIR, 'site.config.json'), 'utf8')); } catch { /* optional */ }
  const envRepo = process.env.GITHUB_REPOSITORY || '';
  config = {
    title: config.title || (envRepo ? envRepo.split('/')[1] : 'Documentation'),
    tagline: config.tagline || '',
    repo: config.repo || envRepo,
    branch: config.branch || 'main',
  };

  // docs
  let nav = [];
  if (await stat(DOCS_DIR)) {
    await fs.cp(DOCS_DIR, path.join(OUT_DIR, 'docs'), {
      recursive: true,
      filter: (src) => !path.basename(src).startsWith('.'),
    });
    const root = await walk(DOCS_DIR, 'docs', 'docs');
    nav = root.items;
  }
  await addExternalDocs(nav);
  await addBenchmarks({ root: ROOT, outDir: OUT_DIR, nav, mdFiles });

  // README
  let readme = null;
  const assets = new Set();
  if (await stat(README)) {
    const text = await fs.readFile(README, 'utf8');
    await fs.copyFile(README, path.join(OUT_DIR, 'README.md'));
    const { body } = parseFrontmatter(text);
    readme = { path: 'README.md', title: firstHeading(body) || 'README' };
    mdFiles.push({ rel: 'README.md', text });
  }

  for (const f of mdFiles) await collectExtraAssets(f.rel, f.text, assets);

  const manifest = {
    generated: new Date().toISOString(),
    config,
    readme,
    nav,
    assets: [...assets].sort(),
  };
  await fs.writeFile(path.join(OUT_DIR, 'docs-manifest.json'), JSON.stringify(manifest, null, 2));
  await fs.writeFile(path.join(OUT_DIR, '.nojekyll'), '');

  const count = (items) => items.reduce((n, i) => n + (i.type === 'group' ? count(i.items) : 1), 0);
  console.log(`Site built in ${posix(path.relative(process.cwd(), OUT_DIR)) || '.'}`);
  console.log(`  README: ${readme ? 'yes' : 'no'} | docs: ${count(nav)} | extra assets: ${assets.size}`);
}

main().catch((err) => { console.error(err); process.exit(1); });
