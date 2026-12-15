/* Docs viewer: renders README.md + docs/**.md from docs-manifest.json. No build step on the client. */
(() => {
  'use strict';

  const $ = (s, el = document) => el.querySelector(s);
  const $$ = (s, el = document) => Array.from(el.querySelectorAll(s));
  const BASE = new URL('.', document.baseURI);

  const els = {
    layout: $('.layout'),
    nav: $('#app-nav'),
    content: $('#app-content'),
    pager: $('#app-pager'),
    toc: $('#app-toc'),
    brand: $('#app-brand'),
    repo: $('#app-repo'),
    menu: $('#app-menu'),
    scrim: $('#app-scrim'),
    searchBtn: $('#app-search-btn'),
    search: $('#app-search'),
    searchInput: $('#app-search-input'),
    searchResults: $('#app-search-results'),
    lightbox: $('#app-lightbox'),
    lightboxImg: $('#app-lightbox img'),
  };

  const state = {
    config: {},
    flat: [],
    bySlug: new Map(),
    byPath: new Map(),
    groupFirst: new Map(),
    assets: new Set(),
    md: new Map(),
    current: null,
    token: 0,
    toc: [],
    index: null,
    indexPromise: null,
  };

  /* ------------------------------------------------------------ utils */
  const esc = (s) => String(s).replace(/[&<>"']/g, (c) => ({ '&': '&amp;', '<': '&lt;', '>': '&gt;', '"': '&quot;', "'": '&#39;' }[c]));
  const escRe = (s) => s.replace(/[.*+?^${}()|[\]\\]/g, '\\$&');
  const safeDecode = (s) => { try { return decodeURIComponent(s); } catch { return s; } };
  const encodePath = (p) => p.split('/').map(encodeURIComponent).join('/');
  const isExternal = (ref) => /^[a-z][a-z0-9+.-]*:/i.test(ref) || ref.startsWith('//');
  const slugify = (t) => t.trim().toLowerCase().replace(/[^\p{L}\p{N}\s_-]/gu, '').replace(/\s/g, '-');
  const rafThrottle = (fn) => { let q = false; return (...a) => { if (q) return; q = true; requestAnimationFrame(() => { q = false; fn(...a); }); }; };

  function splitFrontmatter(src) {
    const m = src.match(/^\uFEFF?---\r?\n([\s\S]*?)\r?\n---[ \t]*(?:\r?\n|$)/);
    return m ? src.slice(m[0].length) : src.replace(/^\uFEFF/, '');
  }

  function resolvePath(ref, fromPath) {
    let p = ref;
    let hash = '';
    const hi = p.indexOf('#');
    if (hi >= 0) { hash = p.slice(hi + 1); p = p.slice(0, hi); }
    const qi = p.indexOf('?');
    if (qi >= 0) p = p.slice(0, qi);
    p = safeDecode(p);
    const parts = p.startsWith('/') ? [] : fromPath.split('/').slice(0, -1);
    for (const seg of p.split('/')) {
      if (!seg || seg === '.') continue;
      if (seg === '..') parts.pop(); else parts.push(seg);
    }
    return { path: parts.join('/'), hash };
  }

  const isServed = (p) => p.startsWith('docs/') || state.assets.has(p);
  const siteUrl = (p) => new URL(encodePath(p), BASE).href;
  const githubUrl = (kind, p) => `https://github.com/${state.config.repo}/${kind}/${state.config.branch}/${encodePath(p)}`;

  function assetUrl(ref, fromPath) {
    if (!ref || isExternal(ref)) return ref;
    const { path } = resolvePath(ref, fromPath);
    if (isServed(path)) return siteUrl(path);
    const c = state.config;
    return c.repo ? `https://raw.githubusercontent.com/${c.repo}/${c.branch}/${encodePath(path)}` : ref;
  }

  const routeBase = (e) => (e.isReadme ? '#/' : '#/docs/' + encodeURI(e.slug));
  const routeHash = (e, anchor) => routeBase(e) + (anchor ? '#' + encodeURIComponent(safeDecode(anchor)) : '');

  /* ---------------------------------------------------------- manifest */
  function indexManifest(m) {
    state.config = m.config || {};
    state.assets = new Set(m.assets || []);
    state.flat = [];

    if (m.readme) {
      const e = { type: 'doc', title: m.readme.title || 'README', slug: '', path: m.readme.path, isReadme: true, trail: [] };
      state.flat.push(e);
      state.byPath.set(e.path.toLowerCase(), e);
    }

    const firstDoc = (g) => {
      for (const it of g.items) {
        if (it.type === 'doc') return state.bySlug.get(it.slug);
        const f = firstDoc(it);
        if (f) return f;
      }
      return null;
    };
    const walk = (items, trail) => {
      for (const it of items) {
        if (it.type === 'group') {
          walk(it.items, [...trail, it.title]);
        } else {
          const e = { ...it, trail };
          state.flat.push(e);
          state.bySlug.set(it.slug, e);
          state.byPath.set(it.path.toLowerCase(), e);
          if (it.source) state.byPath.set(it.source.toLowerCase(), e);
        }
      }
    };
    walk(m.nav || [], []);
    const groups = (items) => {
      for (const it of items) {
        if (it.type !== 'group') continue;
        const f = firstDoc(it);
        if (f) state.groupFirst.set(it.path.toLowerCase(), f);
        groups(it.items);
      }
    };
    groups(m.nav || []);
  }

  /* ----------------------------------------------------------- sidebar */
  function renderNav(nav) {
    const renderItems = (items) =>
      `<ul class="nav-list">${items.map((it) => it.type === 'group'
        ? `<li class="nav-group"><details open><summary>${esc(it.title)}</summary>${renderItems(it.items)}</details></li>`
        : `<li><a class="nav-link" data-key="${esc(it.slug)}" href="#/docs/${esc(encodeURI(it.slug))}">${esc(it.title)}</a></li>`
      ).join('')}</ul>`;

    const readme = state.flat.find((e) => e.isReadme);
    let html = '';
    if (readme) html += `<ul class="nav-list nav-top"><li><a class="nav-link" data-key="__readme" href="#/">README</a></li></ul>`;
    html += renderItems(nav);
    els.nav.innerHTML = html;
  }

  function setActive(entry) {
    const key = entry.isReadme ? '__readme' : entry.slug;
    $$('.nav-link', els.nav).forEach((a) => {
      const on = a.dataset.key === key;
      a.classList.toggle('active', on);
      if (on) {
        a.setAttribute('aria-current', 'page');
        let p = a.parentElement;
        while (p && p !== els.nav) { if (p.tagName === 'DETAILS') p.open = true; p = p.parentElement; }
        a.scrollIntoView({ block: 'nearest' });
      } else {
        a.removeAttribute('aria-current');
      }
    });
  }

  const openNav = () => document.body.classList.add('nav-open');
  const closeNav = () => document.body.classList.remove('nav-open');

  /* ----------------------------------------------------------- routing */
  function parseHash() {
    const raw = location.hash.replace(/^#/, '');
    const i = raw.indexOf('#');
    const p = i >= 0 ? raw.slice(0, i) : raw;
    const anchor = i >= 0 ? safeDecode(raw.slice(i + 1)) : '';
    return { path: safeDecode(p).replace(/^\/+|\/+$/g, ''), anchor };
  }

  async function route() {
    const { path, anchor } = parseHash();
    let entry = null;
    if (path === '' || path.toLowerCase() === 'readme') entry = state.flat.find((e) => e.isReadme) || state.flat[0] || null;
    else if (path.startsWith('docs/')) entry = state.bySlug.get(path.slice(5)) || null;

    if (!entry) {
      state.current = null;
      if (path === '' && !state.flat.length) return showMessage('Nothing here yet', 'Add a <code>README.md</code> or markdown files in <code>docs/</code> and rebuild.');
      return showMessage('Page not found', `There is no page at <code>${esc(path)}</code>. Pick something from the sidebar.`);
    }
    if (state.current === entry) { scrollToAnchor(anchor, true); return; }
    await openEntry(entry, anchor);
  }

  async function openEntry(entry, anchor) {
    const token = ++state.token;
    state.current = entry;
    setActive(entry);
    closeNav();
    if (!state.md.has(entry.path)) {
      els.content.innerHTML = '<div class="skeleton"><span></span><span></span><span></span><span></span><span></span><span></span></div>';
    }
    let md;
    try {
      md = await getMarkdown(entry);
    } catch (err) {
      if (token !== state.token) return;
      state.current = null;
      return showMessage('Could not load this page', `<code>${esc(entry.path)}</code> failed to load (${esc(err.message)}).`);
    }
    if (token !== state.token) return;
    renderDoc(entry, md);
    document.title = entry.isReadme ? state.config.title : `${entry.title} · ${state.config.title}`;
    scrollToAnchor(anchor, false);
  }

  async function getMarkdown(entry) {
    if (state.md.has(entry.path)) return state.md.get(entry.path);
    const res = await fetch(siteUrl(entry.path));
    if (!res.ok) throw new Error('HTTP ' + res.status);
    const text = await res.text();
    state.md.set(entry.path, text);
    return text;
  }

  function findAnchor(id) {
    const q = (n) => { try { return els.content.querySelector('[id="' + n.replace(/(["\\])/g, '\\$1') + '"]'); } catch { return null; } };
    return q(id) || q(id.toLowerCase());
  }

  function scrollToAnchor(anchor, smooth) {
    if (!anchor) { window.scrollTo({ top: 0, behavior: smooth ? 'smooth' : 'instant' }); return; }
    const el = findAnchor(anchor);
    if (el) {
      // an anchor inside a model panel that is hidden: switch the selector to that model first
      const panel = el.closest('.bench-model-panel');
      if (panel && panel.hidden) {
        const sel = $('select[data-bench-select]', els.content);
        if (sel) { sel.value = panel.dataset.model; sel.dispatchEvent(new Event('change')); }
      }
      el.scrollIntoView({ block: 'start', behavior: smooth ? 'smooth' : 'instant' });
    }
    else window.scrollTo({ top: 0, behavior: 'instant' });
  }

  function showMessage(title, html) {
    els.content.innerHTML = `<div class="state"><h2>${esc(title)}</h2><p>${html}</p></div>`;
    els.pager.innerHTML = '';
    els.toc.innerHTML = '';
    els.layout.classList.add('no-toc');
    document.title = state.config.title || 'Documentation';
  }

  /* --------------------------------------------------------- rendering */
  function renderDoc(entry, md) {
    const { frag, toc, hasH1 } = renderMarkdown(entry, md);

    const body = document.createElement('div');
    body.className = 'md';
    if (!entry.isReadme && !hasH1) {
      const h1 = document.createElement('h1');
      h1.textContent = entry.title;
      body.appendChild(h1);
      if (entry.description) {
        const lead = document.createElement('p');
        lead.className = 'lead';
        lead.textContent = entry.description;
        body.appendChild(lead);
      }
    }
    body.appendChild(frag);

    els.content.replaceChildren();
    if (entry.trail.length) {
      const crumbs = document.createElement('div');
      crumbs.className = 'crumbs';
      crumbs.textContent = entry.trail.join(' / ');
      els.content.appendChild(crumbs);
    }
    els.content.appendChild(body);

    if (state.config.repo && !entry.generated) {
      const meta = document.createElement('div');
      meta.className = 'page-meta';
      meta.innerHTML = `<a href="${esc(githubUrl('edit', entry.source || entry.path))}" target="_blank" rel="noopener">Edit this page on GitHub →</a>`;
      els.content.appendChild(meta);
    } else if (entry.generated) {
      const meta = document.createElement('div');
      meta.className = 'page-meta';
      meta.textContent = 'This page is generated when the site is built, from the engine benchmark exports.';
      els.content.appendChild(meta);
    }

    if (!bindModelPicker(entry, toc)) { renderToc(entry, toc); renderPager(entry); }
  }

  function renderMarkdown(entry, md) {
    const src = splitFrontmatter(md);
    const raw = marked.parse(src, { gfm: true, breaks: false, async: false });
    const clean = DOMPurify.sanitize(raw, {
      ADD_TAGS: ['iframe'],
      ADD_ATTR: ['allow', 'allowfullscreen', 'frameborder', 'loading'],
    });
    const tpl = document.createElement('template');
    tpl.innerHTML = clean;
    const root = tpl.content;

    // headings
    const seen = new Map();
    const toc = [];
    const hasH1 = !!root.querySelector('h1');
    $$('h1,h2,h3,h4,h5,h6', root).forEach((h) => {
      let id = h.id || slugify(h.textContent) || 'section';
      const n = seen.get(id) || 0;
      seen.set(id, n + 1);
      if (n) id = `${id}-${n}`;
      h.id = id;
      const a = document.createElement('a');
      a.className = 'anchor';
      a.href = routeHash(entry, id);
      a.setAttribute('aria-label', 'Link to this section');
      a.textContent = '#';
      h.prepend(a);
      if (h.tagName === 'H2' || h.tagName === 'H3') {
        toc.push({ id, level: h.tagName === 'H2' ? 2 : 3, text: h.textContent.replace(/^#/, '').trim(), model: h.closest('[data-model]')?.dataset.model || '' });
      }
    });

    // links
    $$('a[href]', root).forEach((a) => {
      if (a.classList.contains('anchor')) return;
      const href = a.getAttribute('href');
      if (href.startsWith('#')) { a.setAttribute('href', routeHash(entry, href.slice(1))); return; }
      if (isExternal(href)) {
        if (/^(https?:)?\/\//i.test(href)) { a.target = '_blank'; a.rel = 'noopener noreferrer'; }
        return;
      }
      const { path, hash } = resolvePath(href, entry.path);
      const lower = path.toLowerCase();
      const target = state.byPath.get(lower);
      if (target) { a.setAttribute('href', routeHash(target, hash)); return; }
      const gf = state.groupFirst.get(lower);
      if (gf) { a.setAttribute('href', routeHash(gf, '')); return; }
      if (path && isServed(path)) { a.setAttribute('href', siteUrl(path) + (hash ? '#' + hash : '')); a.target = '_blank'; a.rel = 'noopener'; return; }
      if (path && state.config.repo) {
        a.setAttribute('href', githubUrl('blob', path) + (hash ? '#' + hash : ''));
        a.target = '_blank'; a.rel = 'noopener';
      }
    });

    // media
    $$('img', root).forEach((img) => {
      const s = img.getAttribute('src');
      if (!s) return;
      img.setAttribute('src', assetUrl(s, entry.path));
      img.loading = 'lazy';
      img.decoding = 'async';
      img.addEventListener('error', () => { img.classList.add('img-broken'); img.removeAttribute('src'); img.title = s; if (!img.alt) img.alt = 'Image not found: ' + s; }, { once: true });
      img.addEventListener('load', () => { if (img.naturalWidth > 260 && !img.closest('a')) img.classList.add('zoomable'); }, { once: true });
    });
    $$('video, audio', root).forEach((m) => {
      const s = m.getAttribute('src'); if (s) m.setAttribute('src', assetUrl(s, entry.path));
      const p = m.getAttribute('poster'); if (p) m.setAttribute('poster', assetUrl(p, entry.path));
      m.setAttribute('playsinline', '');
      if (!m.hasAttribute('autoplay')) m.setAttribute('preload', 'metadata');
      if (m.tagName === 'VIDEO' && !m.hasAttribute('controls') && !m.hasAttribute('autoplay')) m.setAttribute('controls', '');
    });
    $$('source[src]', root).forEach((s) => s.setAttribute('src', assetUrl(s.getAttribute('src'), entry.path)));
    $$('iframe', root).forEach((f) => {
      let ok = false;
      try {
        const u = new URL(f.getAttribute('src') || '', 'https://x.invalid');
        ok = u.protocol === 'https:' && /^(www\.)?(youtube\.com|youtube-nocookie\.com)$|^player\.vimeo\.com$/.test(u.hostname);
      } catch { /* drop */ }
      if (!ok) { f.remove(); return; }
      f.loading = 'lazy';
      f.setAttribute('allowfullscreen', '');
      const wrap = document.createElement('div');
      wrap.className = 'embed';
      f.replaceWith(wrap);
      wrap.appendChild(f);
    });

    // tables
    $$('table', root).forEach((t) => {
      const w = document.createElement('div');
      w.className = 'table-wrap';
      t.replaceWith(w);
      w.appendChild(t);
    });

    // GitHub-style callouts: > [!NOTE]
    $$('blockquote', root).forEach((bq) => {
      const p = bq.firstElementChild;
      if (!p || p.tagName !== 'P') return;
      const m = p.innerHTML.match(/^\s*\[!(NOTE|TIP|IMPORTANT|WARNING|CAUTION)\]\s*(?:<br\s*\/?>)?\s*/i);
      if (!m) return;
      const kind = m[1].toLowerCase();
      p.innerHTML = p.innerHTML.slice(m[0].length);
      if (!p.textContent.trim() && !p.children.length) p.remove();
      const box = document.createElement('div');
      box.className = `callout callout-${kind}`;
      const title = document.createElement('div');
      title.className = 'callout-title';
      title.textContent = kind;
      box.appendChild(title);
      while (bq.firstChild) box.appendChild(bq.firstChild);
      bq.replaceWith(box);
    });

    // code blocks
    $$('pre', root).forEach((pre) => {
      const code = pre.querySelector(':scope > code');
      if (!code) return;
      const lang = ((code.className.match(/language-([\w+#-]+)/) || [])[1] || '').toLowerCase();
      if (lang && window.hljs && hljs.getLanguage(lang)) { try { hljs.highlightElement(code); } catch { /* plain */ } }
      const wrap = document.createElement('div');
      wrap.className = 'code-block';
      wrap.innerHTML = `<div class="code-head"><span class="code-lang">${esc(lang || 'text')}</span><button type="button" class="copy-btn">Copy</button></div>`;
      pre.replaceWith(wrap);
      wrap.appendChild(pre);
    });

    return { frag: root, toc, hasH1 };
  }

  /* ------------------------------------------------ benchmark model selector */
  // The generated "Latest results" page holds one .bench-model-panel per model and a <select data-bench-select> on top.
  // Show the selected panel, hide the others, and keep "On this page" to the headings of the selected model.
  function bindModelPicker(entry, toc) {
    const sel = $('select[data-bench-select]', els.content);
    if (!sel) return false;
    const apply = () => {
      $$('.bench-model-panel', els.content).forEach((p) => { p.hidden = p.dataset.model !== sel.value; });
      renderToc(entry, toc.filter((t) => !t.model || t.model === sel.value));
    };
    sel.addEventListener('change', apply);
    apply();
    renderPager(entry);
    return true;
  }

  /* --------------------------------------------------------- toc / pager */
  function renderToc(entry, toc) {
    els.layout.classList.toggle('no-toc', toc.length < 2);
    if (toc.length < 2) { els.toc.innerHTML = ''; state.toc = []; return; }
    els.toc.innerHTML = `<p class="toc-title">On this page</p><ul>${toc.map((t) =>
      `<li><a class="lvl-${t.level}" href="${esc(routeHash(entry, t.id))}">${esc(t.text)}</a></li>`).join('')}</ul>`;
    const links = $$('a', els.toc);
    state.toc = toc.map((t, i) => ({ el: findAnchor(t.id), link: links[i] })).filter((t) => t.el);
    updateSpy();
  }

  function updateSpy() {
    if (!state.toc.length) return;
    let active = null;
    for (const t of state.toc) {
      if (t.el.getBoundingClientRect().top <= 110) active = t; else break;
    }
    state.toc.forEach((t) => t.link.classList.toggle('active', t === active));
    if (active) active.link.scrollIntoView({ block: 'nearest' });
  }

  function renderPager(entry) {
    const i = state.flat.indexOf(entry);
    const prev = state.flat[i - 1];
    const next = state.flat[i + 1];
    const link = (e, cls, label) => e
      ? `<a class="pager-link ${cls}" href="${esc(routeHash(e, ''))}"><span class="pager-label">${label}</span><span class="pager-title">${esc(e.title)}</span></a>`
      : '';
    els.pager.innerHTML = link(prev, 'prev', '← Previous') + link(next, 'next', 'Next →');
  }

  /* ------------------------------------------------------------ search */
  const cleanInline = (s) => s
    .replace(/!\[[^\]]*\]\([^)]*\)/g, ' ')
    .replace(/\[([^\]]+)\]\([^)]*\)/g, '$1')
    .replace(/<[^>]+>/g, ' ')
    .replace(/[`*_>|~#]/g, ' ');

  function buildDocIndex(entry, md) {
    const lines = splitFrontmatter(md).split(/\r?\n/);
    const headings = [];
    const kept = [];
    let fence = false;
    for (const line of lines) {
      if (/^\s*(```|~~~)/.test(line)) { fence = !fence; continue; }
      if (!fence) {
        const m = line.match(/^#{1,6}\s+(.+?)\s*#*\s*$/);
        if (m) { const t = cleanInline(m[1]).trim(); headings.push({ text: t, lower: t.toLowerCase(), id: slugify(t) }); }
      }
      kept.push(line);
    }
    const text = cleanInline(kept.join(' ')).replace(/\s+/g, ' ').trim();
    return { entry, text, lower: text.toLowerCase(), tlower: entry.title.toLowerCase(), headings };
  }

  function ensureIndex() {
    if (state.index) return Promise.resolve(state.index);
    if (!state.indexPromise) {
      state.indexPromise = Promise.all(state.flat.map(async (e) => {
        try { return buildDocIndex(e, await getMarkdown(e)); } catch { return null; }
      })).then((r) => (state.index = r.filter(Boolean)));
    }
    return state.indexPromise;
  }

  const highlight = (text, terms) => {
    if (!terms.length) return esc(text);
    const re = new RegExp('(' + terms.map(escRe).join('|') + ')', 'gi');
    return text.split(re).map((p, i) => (i % 2 ? `<mark>${esc(p)}</mark>` : esc(p))).join('');
  };

  function runSearch(q) {
    const terms = q.toLowerCase().split(/\s+/).filter(Boolean);
    if (!terms.length) {
      return state.flat.slice(0, 10).map((e) => ({ entry: e, snippet: '', anchor: '' }));
    }
    const out = [];
    for (const d of state.index || []) {
      const hay = d.tlower + ' ' + d.lower;
      if (!terms.every((t) => hay.includes(t))) continue;
      let score = 0;
      for (const t of terms) {
        if (d.tlower.includes(t)) score += 10;
        if (d.headings.some((h) => h.lower.includes(t))) score += 5;
        let c = 0, from = 0, idx;
        while (c < 5 && (idx = d.lower.indexOf(t, from)) >= 0) { c++; from = idx + t.length; }
        score += c;
      }
      const hit = d.headings.find((h) => terms.every((t) => h.lower.includes(t)));
      const pos = d.lower.indexOf(terms[0]);
      let snippet = '';
      if (pos >= 0) {
        const s = Math.max(0, pos - 60);
        snippet = (s > 0 ? '…' : '') + d.text.slice(s, pos + 140) + (pos + 140 < d.text.length ? '…' : '');
      }
      out.push({ entry: d.entry, snippet, anchor: hit ? hit.id : '', score });
    }
    return out.sort((a, b) => b.score - a.score).slice(0, 20);
  }

  let selected = 0;
  function renderResults() {
    const q = els.searchInput.value.trim();
    const terms = q.toLowerCase().split(/\s+/).filter(Boolean);
    if (terms.length && !state.index) { els.searchResults.innerHTML = '<li class="results-empty">Indexing…</li>'; return; }
    const res = runSearch(q);
    if (!res.length) { els.searchResults.innerHTML = '<li class="results-empty">No results</li>'; return; }
    els.searchResults.innerHTML = res.map((r, i) => {
      const trail = r.entry.trail.length ? `<span class="result-path">${esc(r.entry.trail.join(' / '))}</span>` : '';
      return `<li><a href="${esc(routeHash(r.entry, r.anchor))}" class="${i === 0 ? 'selected' : ''}">
        <div class="result-title">${highlight(r.entry.title, terms)}${trail}</div>
        ${r.snippet ? `<div class="result-snippet">${highlight(r.snippet, terms)}</div>` : ''}</a></li>`;
    }).join('');
    selected = 0;
  }

  function openSearch() {
    els.search.hidden = false;
    els.searchInput.value = '';
    els.searchInput.focus();
    renderResults();
    ensureIndex().then(renderResults);
  }
  const closeSearch = () => { els.search.hidden = true; };

  function moveSelection(d) {
    const items = $$('a', els.searchResults);
    if (!items.length) return;
    items[selected]?.classList.remove('selected');
    selected = (selected + d + items.length) % items.length;
    items[selected].classList.add('selected');
    items[selected].scrollIntoView({ block: 'nearest' });
  }

  /* ----------------------------------------------------------- events */
  function copyText(text) {
    if (navigator.clipboard && window.isSecureContext) return navigator.clipboard.writeText(text);
    return new Promise((resolve) => {
      const ta = document.createElement('textarea');
      ta.value = text; ta.style.position = 'fixed'; ta.style.opacity = '0';
      document.body.appendChild(ta); ta.select();
      try { document.execCommand('copy'); } catch { /* ignore */ }
      ta.remove(); resolve();
    });
  }

  function bindEvents() {
    window.addEventListener('hashchange', route);
    window.addEventListener('scroll', rafThrottle(updateSpy), { passive: true });

    els.menu.addEventListener('click', () => document.body.classList.toggle('nav-open'));
    els.scrim.addEventListener('click', closeNav);
    els.searchBtn.addEventListener('click', openSearch);
    els.search.addEventListener('click', (e) => { if (e.target.closest('[data-close]') || e.target.closest('a')) closeSearch(); });
    els.searchInput.addEventListener('input', renderResults);
    els.searchInput.addEventListener('keydown', (e) => {
      if (e.key === 'ArrowDown') { e.preventDefault(); moveSelection(1); }
      else if (e.key === 'ArrowUp') { e.preventDefault(); moveSelection(-1); }
      else if (e.key === 'Enter') {
        const a = $$('a', els.searchResults)[selected];
        if (a) { location.hash = a.getAttribute('href'); closeSearch(); }
      }
    });

    els.content.addEventListener('click', (e) => {
      const btn = e.target.closest('.copy-btn');
      if (btn) {
        const code = btn.closest('.code-block').querySelector('pre');
        copyText(code.textContent).then(() => {
          btn.textContent = 'Copied';
          setTimeout(() => { btn.textContent = 'Copy'; }, 1500);
        });
        return;
      }
      const img = e.target.closest('img.zoomable');
      if (img) { els.lightboxImg.src = img.currentSrc || img.src; els.lightboxImg.alt = img.alt; els.lightbox.hidden = false; }
    });
    els.lightbox.addEventListener('click', () => { els.lightbox.hidden = true; els.lightboxImg.removeAttribute('src'); });

    document.addEventListener('keydown', (e) => {
      const typing = /^(INPUT|TEXTAREA|SELECT)$/.test(document.activeElement?.tagName || '');
      if ((e.key === 'k' || e.key === 'K') && (e.ctrlKey || e.metaKey)) { e.preventDefault(); els.search.hidden ? openSearch() : closeSearch(); }
      else if (e.key === '/' && !typing && els.search.hidden) { e.preventDefault(); openSearch(); }
      else if (e.key === 'Escape') {
        if (!els.search.hidden) closeSearch();
        else if (!els.lightbox.hidden) els.lightbox.click();
        else closeNav();
      }
    });
    if (/Mac|iPhone|iPad/.test(navigator.platform)) { const k = $('.search-btn kbd'); if (k) k.textContent = '⌘ K'; }
  }

  /* ------------------------------------------------------------- init */
  async function init() {
    if (!window.marked || !window.DOMPurify) {
      return showMessage('Could not load the markdown renderer', 'The viewer needs <code>marked</code> and <code>DOMPurify</code> from the jsDelivr CDN. Check your connection or content blocker.');
    }
    let manifest;
    try {
      const res = await fetch('docs-manifest.json', { cache: 'no-cache' });
      if (!res.ok) throw new Error('HTTP ' + res.status);
      manifest = await res.json();
    } catch (err) {
      return showMessage('Site data not found',
        `<code>docs-manifest.json</code> could not be loaded (${esc(err.message)}).<br>Build the site with <code>node scripts/build-site.mjs</code> and serve the <code>_site</code> folder, for example <code>python -m http.server -d _site 8000</code>.`);
    }

    indexManifest(manifest);
    const cfg = state.config;
    els.brand.textContent = cfg.title || 'Documentation';
    document.title = cfg.title || 'Documentation';
    if (cfg.tagline) { const d = $('meta[name=description]'); if (d) d.content = cfg.tagline; }
    if (cfg.repo) { els.repo.href = `https://github.com/${cfg.repo}`; els.repo.hidden = false; }

    renderNav(manifest.nav || []);
    bindEvents();
    route();
  }

  init();
})();
