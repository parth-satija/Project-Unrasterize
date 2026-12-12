---
title: How this site works
description: Where the pages come from and how they get published.
---

# How this site works

This documentation site is generated straight from the repository. There is nothing to maintain besides the markdown files themselves.

| Source | Becomes |
| --- | --- |
| `README.md` | The **README** page (the site's home) |
| `docs/**/*.md` | One page each, in the sidebar |
| `docs/<folder>/` | A **category** in the sidebar |
| Images, GIFs, videos in `docs/` | Served next to the pages and usable from markdown |

## Publishing

On every push that touches `README.md`, `docs/` or `site/`, the workflow in `.github/workflows/pages.yml` runs `scripts/build-site.mjs`, which assembles a `_site` folder and deploys it to GitHub Pages.

> [!NOTE]
> One-time setup: open the repository on GitHub, go to **Settings → Pages**, and set **Source** to **GitHub Actions**.

## Previewing locally

```bash
node scripts/build-site.mjs
python -m http.server -d _site 8000
```

Then open <http://localhost:8000>. Re-run the build command after editing docs.

## Next

See [Writing docs](../guides/01-writing-docs.md) for the folder and front matter conventions.
