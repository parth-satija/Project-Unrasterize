---
title: Writing docs
description: Folder layout, ordering, front matter, links and media.
---

# Writing docs

## Folders are categories

Every folder inside `docs/` becomes a category in the sidebar, and nesting works to any depth.

```text
docs/
├── getting-started/
│   ├── _category.json
│   └── 01-how-this-site-works.md
├── guides/
│   ├── _category.json
│   ├── 01-writing-docs.md
│   └── 02-markdown-and-media.md
└── assets/
    └── diagram.svg
```

Folders that contain no markdown (like `assets/`) are not shown, so keep shared images wherever you like.

## Ordering and names

- A numeric prefix (`01-`, `02-`) sets the order and is stripped from the title and URL.
- Without a prefix, pages are sorted alphabetically.
- `_category.json` customises a folder: `{ "label": "Guides", "order": 2 }`.
- Files and folders starting with `_` or `.` are ignored.
- `index.md` inside a folder is placed first in that category.

## Front matter (optional)

```yaml
---
title: Page title        # default: the first # heading, then the file name
description: One line    # shown under the title when the page has no # heading
order: 3                 # overrides the filename prefix
draft: true              # hide the page from the site
---
```

## Linking

Use ordinary relative links. They work on GitHub and on the site.

- Another doc: `[Overview](../getting-started/01-how-this-site-works.md)`
- A section: `[Folders](#folders-are-categories)`
- A file elsewhere in the repo links to its GitHub page automatically.

## Images, GIFs and video

Put media anywhere under `docs/` and reference it relatively. Media referenced from `README.md` (for example `plots/result.png`) is copied into the site at build time.

```markdown
![Pipeline diagram](../assets/diagram.svg)
![Training run](./media/training.gif)
```

Large images open in a zoomed view when clicked. For video, use an HTML tag:

```html
<video src="./media/demo.mp4" controls></video>
```

YouTube and Vimeo embeds via `<iframe>` are supported; other iframes are removed.

> [!TIP]
> Files tracked with Git LFS under `docs/` are fetched during the deploy, so LFS-stored GIFs work too. Keep GIFs reasonably small (a few MB) so pages stay fast.
