# Parikalp design system

Drop this file into any project folder to reproduce the CADFinder look. Everything here is
copy-paste CSS: no framework, no build step, no dependency. It is a **light, warm, quiet**
system built for tools people stare at for hours.

Contrast figures below are computed from the actual hex values, not estimated.

---

## 1. The idea

Four rules the whole system follows. Break them and it stops looking like itself.

1. **Warm paper, not white.** The page is `#F6F4EF`. Pure white under a 3D viewer or a dense
   table is tiring; a warm ground keeps long sessions comfortable.
2. **Colour means something.** Navy is the product. Green means *matched*, rust means *differs*,
   grey means *nothing notable*. The orange from the logo is decoration only and never carries
   meaning, because at `3.2:1` it is not readable enough to.
3. **One bold thing per screen.** Everything else stays grey-on-paper. On CADFinder's search screen
   the bold thing is the explanation panel, not the 3D viewers.
4. **Motion explains, never decorates.** One easing curve, short durations, and nothing moves
   unless it is showing what changed.

---

## 2. Tokens

Paste into your stylesheet unchanged. Every other rule in this document depends on these names.

```css
:root {
  --bg: #F6F4EF;        /* warm paper, not glaring white */
  --panel: #FCFBF8;     /* cards sit slightly above the page */
  --sunk: #EFECE5;      /* rails, wells, inactive chips */
  --line: #E3DED3;      /* hairlines */
  --line-strong: #CDC6B8;
  --ink: #1F2E4D;       /* brand navy, softened for text */
  --ink-soft: #586280;  /* secondary text */
  --navy: #22385C;      /* primary buttons, active states */
  --on-navy: #F7F3EA;   /* brand ivory, for text on navy */
  --seed: #D9692A;      /* brand orange: DECORATION ONLY */
  --good: #2C6649;  --good-bg: #E5EEE8;
  --bad:  #9E412C;  --bad-bg:  #F6E8E3;
  --neutral: #9AA2B4;
  --focus: #3D6FB6;
  --radius: 10px;
  --ease: cubic-bezier(.2, .8, .2, 1);   /* quick start, soft landing */
  --font: "Segoe UI Variable Text", "Segoe UI", system-ui, -apple-system, sans-serif;
}
* { box-sizing: border-box; }
[hidden] { display: none !important; }
body { margin: 0; background: var(--bg); color: var(--ink);
       font: 14px/1.5 var(--font); -webkit-font-smoothing: antialiased; }
```

### Measured contrast

| Pair | Ratio | WCAG AA (4.5:1) |
| --- | --- | --- |
| `--ink` on `--bg` — body text | **12.3:1** | pass |
| `--ink` on `--panel` — text on cards | **13.0:1** | pass |
| `--ink-soft` on `--bg` — secondary text | **5.5:1** | pass |
| `--on-navy` on `--navy` — primary button | **10.6:1** | pass |
| `--good` on `--good-bg` — "matches" chip | **5.7:1** | pass |
| `--bad` on `--bad-bg` — "differs" chip | **5.4:1** | pass |
| `--focus` on `--bg` — focus ring | **4.6:1** | pass |
| `--seed` on `--bg` — brand orange | 3.2:1 | **fails** — never use for text |

That last row is the reason `--seed` is decoration only. If you need the brand orange on a
button or a label, darken it to `#B44A15` (5.0:1) first.

---

## 3. Type

One family, the platform's own UI face. Brand personality lives in the logo and the colour, not
in a display typeface — a tool that shouts in a serif reads as a brochure.

| Role | Size | Weight | Colour |
| --- | --- | --- | --- |
| Page title | 22px | 600 | `--ink` |
| Section heading | 16px | 600 | `--ink` |
| Small heading / label | 13px | 600 | `--ink-soft` |
| Body | 14px | 400 | `--ink` |
| Secondary, paths, meta | 12.5px | 400 | `--ink-soft` |
| Chips, captions | 12px | 400 | inherits |

Numbers in tables and scores get `font-variant-numeric: tabular-nums` so columns do not jitter
as values change.

---

## 4. Layout

A fixed rail beside a scrolling page. The rail holds navigation and the current context; it
never scrolls away.

```
┌──────────┬────────────────────────────────┐
│  logo    │  Page title                    │
│  name    │  one line of plain explanation  │
│          │                                │
│  nav     │  ┌──── card ─────────────────┐ │
│  nav     │  │                           │ │
│  nav     │  └───────────────────────────┘ │
│          │  ┌──── card ─────────────────┐ │
│  ──────  │  └───────────────────────────┘ │
│  context │                                │
└──────────┴────────────────────────────────┘
  232px                 fluid
```

```css
.app  { display: grid; grid-template-columns: 232px 1fr; height: 100vh; }
nav.side { background: var(--sunk); border-right: 1px solid var(--line);
           display: flex; flex-direction: column; padding: 18px 12px; gap: 2px; }
main  { overflow: auto; padding: 28px 32px 48px; }
.card { background: var(--panel); border: 1px solid var(--line);
        border-radius: var(--radius); padding: 18px 20px; margin-bottom: 16px; }
```

Spacing uses a 4px step: `4 8 12 14 16 18 20 28`. Card padding is `18px 20px`; gaps between
cards are `16px`; the page gutter is `28px 32px`.

---

## 5. Components

### Navigation

The active item gets a brand-orange edge, not a filled block — the fill would compete with the
primary button.

```css
nav.side a { display: flex; align-items: center; gap: 10px; min-height: 40px;
             padding: 0 12px; border-radius: 8px; color: var(--ink); text-decoration: none;
             transition: background .2s var(--ease), padding .2s var(--ease); }
nav.side a:hover { background: #E6E2D9; padding-left: 15px; }
nav.side a[aria-current="page"] { background: var(--panel); font-weight: 600;
                                  box-shadow: inset 3px 0 0 var(--seed); }
```

### Buttons

40px tall, which clears the 44px touch guidance once the 4px gap between controls is counted.

```css
.btn { display: inline-flex; align-items: center; justify-content: center; white-space: nowrap;
       height: 40px; min-width: 44px; padding: 0 16px; border-radius: 8px;
       border: 1px solid var(--line-strong); background: var(--panel); color: var(--ink);
       text-decoration: none; cursor: pointer;
       transition: background .18s var(--ease), transform .12s var(--ease),
                   box-shadow .2s var(--ease); }
.btn:hover           { background: #F2EFE8; }
.btn:active:not(:disabled) { transform: scale(.97); }
.btn:disabled        { opacity: .5; cursor: default; }
.btn.primary         { background: var(--navy); border-color: var(--navy);
                       color: var(--on-navy); font-weight: 600; }
.btn.primary:hover   { background: #2C4570; transform: translateY(-1px);
                       box-shadow: 0 4px 12px rgba(34, 56, 92, .22); }
.btn.quiet           { border-color: transparent; background: transparent; color: var(--ink-soft); }
.btn.quiet:hover     { background: var(--sunk); color: var(--ink); }
```

One primary button per screen. Destructive actions use `.btn.quiet`, never a red fill: red
fill makes people hesitate over routine things.

### Chips

```css
.tag      { display: inline-block; padding: 1px 8px; border-radius: 99px; font-size: 12px;
            background: var(--sunk); color: var(--ink-soft); }
.tag.good { background: var(--good-bg); color: var(--good); }
.tag.bad  { background: var(--bad-bg);  color: var(--bad); }
```

### Inputs

```css
input[type=text], input[type=number], select {
  height: 40px; padding: 0 12px; border: 1px solid var(--line-strong);
  border-radius: 8px; background: #FFFEFB;
  transition: border-color .18s var(--ease), box-shadow .18s var(--ease); }
input:focus, select:focus { border-color: var(--navy); outline: none;
  box-shadow: 0 0 0 3px rgba(61, 111, 182, .15); }
:focus-visible { outline: 2px solid var(--focus); outline-offset: 2px; border-radius: 6px; }
```

### Segmented picker

For a small set of mutually exclusive choices where each needs a line of explanation. A
native radio in each label keeps it keyboard- and screen-reader-correct.

```css
.levels { display: grid; grid-template-columns: repeat(4, 1fr); overflow: hidden;
          border: 1px solid var(--line-strong); border-radius: var(--radius); margin: 8px 0 14px; }
.levels label { position: relative; padding: 12px 14px; cursor: pointer;
                background: #FFFEFB; border-left: 1px solid var(--line);
                transition: background .22s var(--ease); }
.levels label:first-child { border-left: 0; }
.levels input { position: absolute; opacity: 0; }   /* real radio, visually replaced */
.levels label:has(input:checked) { background: #EAF0F7; box-shadow: inset 0 -3px 0 var(--navy); }
.levels label:has(input:focus-visible) { outline: 2px solid var(--focus); outline-offset: -2px; }
```

### Record row

A lettered tile, the name, a shortened path, then status chips. Use for any list of things the
user owns.

```css
.db { display: grid; grid-template-columns: 40px 1fr auto; gap: 14px; align-items: center;
      padding: 12px 4px; border-top: 1px solid var(--line); }
.db:first-child { border-top: 0; }
.db .ico  { width: 40px; height: 40px; border-radius: 10px; display: grid; place-items: center;
            background: var(--sunk); color: var(--navy); font-weight: 600; font-size: 16px; }
.db.active .ico { background: var(--navy); color: var(--on-navy); }
.db .name { font-size: 14.5px; font-weight: 600; }
.db .path { font-size: 12.5px; color: var(--ink-soft);
            overflow: hidden; text-overflow: ellipsis; white-space: nowrap; }
```

Shorten long paths in the middle and keep the full value in `title=`, so the row never wraps:
`…\last\three\segments`.

### Note box

A tinted aside with a coloured spine. `--seed`-free: use `--bad` for a warning, `--good` for
reassurance.

```css
.note { position: relative; background: #FFF; border: 1px solid var(--good);
        border-left-width: 0; border-radius: 3px; padding: 12px 16px 12px 20px; }
.note::before { content: ""; position: absolute; left: 0; top: 0; bottom: 0; width: 4px;
                background: var(--good); }
.note h4 { margin: 0 0 4px; font-size: 13px; color: var(--good); }
```

### Drop zone

```css
.drop { border: 1.5px dashed var(--line-strong); border-radius: var(--radius); padding: 18px;
        text-align: center; background: #FFFEFB; cursor: pointer;
        transition: border-color .2s var(--ease), background .2s var(--ease),
                    transform .2s var(--ease); }
.drop:hover { border-color: var(--navy); }
.drop.over  { border-color: var(--navy); background: #EEF2F8; transform: scale(1.01); }
```

### Flip card

For reference material: a short front, detail on the back.

```css
.pc { perspective: 1200px; height: 340px; background: none; border: 0; padding: 0;
      font: inherit; color: inherit; text-align: left; cursor: pointer; }
.pc .inner { position: relative; width: 100%; height: 100%; transform-style: preserve-3d;
             transition: transform .5s var(--ease); }
.pc[aria-pressed="true"] .inner { transform: rotateY(180deg); }
.pc .face { position: absolute; inset: 0; backface-visibility: hidden; padding: 16px;
            display: flex; flex-direction: column;
            background: var(--panel); border: 1px solid var(--line); border-radius: 12px; }
.pc .back { transform: rotateY(180deg); }
```

Use a real `<button aria-pressed>` so it is reachable by keyboard and announced correctly.

### Data bars

A labelled row, a bar whose length is the value and whose colour is the verdict, then the
number and its rank. **The number is always present** — colour alone never carries the result.

```css
.bars { display: grid; grid-template-columns: 150px 1fr 44px 56px; gap: 6px 10px;
        align-items: center; font-size: 12.5px; }
.bars .bar   { height: 6px; background: var(--sunk); border-radius: 99px; overflow: hidden; }
.bars .bar i { display: block; height: 100%; border-radius: 99px;
               transform-origin: left; animation: grow .6s var(--ease) both; }
.bars .v, .bars .r { text-align: right; color: var(--ink-soft);
                     font-variant-numeric: tabular-nums; }
```

### Tables

```css
table { width: 100%; border-collapse: collapse; }
th, td { text-align: left; padding: 9px 10px; border-top: 1px solid var(--line);
         vertical-align: top; }
th { font-size: 12.5px; font-weight: 600; color: var(--ink-soft); border-top: 0; }
tr.click { cursor: pointer; }
tr.click:hover td { background: #F4F1EA; }
```

### Toast

```css
.toast { position: fixed; bottom: 20px; left: 50%; transform: translate(-50%, 12px);
         background: var(--navy); color: var(--on-navy); padding: 10px 18px; border-radius: 8px;
         opacity: 0; pointer-events: none; z-index: 10;
         transition: opacity .25s var(--ease), transform .3s var(--ease); }
.toast.on { opacity: 1; transform: translate(-50%, 0); }
```

---

## 6. Motion

One curve, `--ease`, everywhere. Durations: **120ms** for a press, **180–220ms** for hover and
colour, **300–350ms** for something appearing, **500ms** for a card flip. Nothing longer.

```css
@keyframes rise    { from { opacity: 0; transform: translateY(6px); } }
@keyframes page-in { from { opacity: 0; transform: translateY(8px); } }
@keyframes pop     { from { opacity: 0; transform: scale(.96); } }
@keyframes grow    { from { transform: scaleX(0); } }
@keyframes sheen   { to   { background-position: -200% 0; } }

/* stagger a list as it arrives: the one orchestrated moment per screen */
.arrive > * { animation: rise .4s var(--ease) both; }
.arrive > *:nth-child(2) { animation-delay: .04s; }
.arrive > *:nth-child(3) { animation-delay: .08s; }
.arrive > *:nth-child(n+4) { animation-delay: .12s; }

@media (prefers-reduced-motion: reduce) {
  * { animation: none !important; transition: none !important; }
}
```

A progress bar that is genuinely working earns a moving sheen; a static one does not:

```css
.progress   { height: 8px; background: var(--sunk); border-radius: 99px; overflow: hidden; }
.progress i { display: block; height: 100%; width: 0; border-radius: 99px;
              transition: width .6s var(--ease);
              background: linear-gradient(90deg, var(--navy), #3E5C8A, var(--navy))
                          0 0 / 200% 100%;
              animation: sheen 1.6s linear infinite; }
```

---

## 7. Non-negotiables

These are the quality floor. They cost nothing up front and are painful to retrofit.

- **Every control ≥ 40px tall** with ≥ 4px between neighbours.
- **`:focus-visible` on everything interactive.** Never `outline: none` without a replacement.
- **Nothing conveyed by colour alone.** A red bar also shows its number; a status dot also has
  a text label.
- **Icon-only buttons carry `aria-label`** and a `title`.
- **`prefers-reduced-motion` turns all motion off**, in one rule.
- **Real controls underneath.** Radios, buttons and checkboxes stay in the DOM and are styled,
  never replaced by `<div>`s.
- **No dark-mode toggle.** This is a light system. A half-maintained dark theme is worse than none.

---

## 8. Brand assets

| File | What it is | Where it goes |
| --- | --- | --- |
| `logo.png` | Full mark: tree, geometric ring, PARIKALP wordmark. Navy strokes on **transparent** | sidebar, document headers |
| `logo_light.png` | Same mark recoloured ivory `#F7F3EA`, orange seed kept | anything on a navy ground |
| `icon.ico` | Multi-size: tree roundel at 16/24/32/48px, full mark at 64/128/256px | app icon, favicon |

The icon carries **different artwork per size** deliberately. A wordmark is unreadable at 16px,
so small sizes get the emblem alone and large sizes get the full mark. Pillow's
`save(sizes=...)` cannot do this — it rescales one image — so the `.ico` container is written
by hand with one PNG per size.

On a dark ground, swap to `logo_light.png`. The navy mark on a navy band is invisible; that is
a mistake worth naming because it is invisible in review too.

---

## 9. What this system avoids

Deliberate omissions. If you add them back, it stops looking like this.

- Gradients as decoration. The only gradient is the progress sheen, which signals activity.
- Drop shadows on resting elements. Shadows appear on hover for the primary button alone.
- More than one border radius. `10px` for containers, `8px` for controls, `99px` for chips.
- All-caps tracked-out eyebrow labels above headings.
- A second typeface for display text.
- Per-card hover lift. Cards are surfaces, not buttons.
- Numbered `01 / 02 / 03` markers on anything that is not genuinely a sequence.
- Emoji as interface icons.

---

## 10. Minimal starter

```html
<!doctype html>
<html lang="en">
<head>
<meta charset="utf-8">
<meta name="viewport" content="width=device-width, initial-scale=1">
<title>App</title>
<style>/* paste §2 tokens, then the components you need */</style>
</head>
<body>
<div class="app">
  <nav class="side" aria-label="Main">
    <img src="logo.png" alt="Parikalp" style="width:132px;margin:0 auto;display:block">
    <a href="#home" data-nav="home" aria-current="page">Home</a>
    <a href="#settings" data-nav="settings">Settings</a>
  </nav>
  <main>
    <h1>Page title</h1>
    <p class="soft">One line saying what this page is for.</p>
    <div class="card">
      <h2>Section</h2>
      <button class="btn primary">Do the thing</button>
      <button class="btn">Secondary</button>
    </div>
  </main>
</div>
</body>
</html>
```

---

*Parikalp Solutions Pvt Ltd · parikalp.com · design system as shipped in CADFinder 1.0.0, 2026-11-30*
