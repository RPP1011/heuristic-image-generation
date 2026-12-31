# Postcard Studio in the browser

[Live studio](https://rpp1011.github.io/heuristic-image-generation/) · [Static site files](../../docs/) · [Scene format](../SCENE_FORMAT.md) · [Prompt lab](../promptcraft/README.md)

**Poster maker** turns a supported prompt into a plan, an editable scene and
a PNG. Type a prompt or click a thumbnail. Choose a seed and a resolution
from 256 to 2048 pixels square. The die picks a new seed and regenerates.
Use the same seed to compare changes in the prompt. Ctrl+Enter or Cmd+Enter
also generates. The resolution and codec apply when you render.

Choose one of [seven settings](../../README.md#what-can-i-draw). With **Auto**,
the prompt can include “ink”, “cut paper” or “neon”. Otherwise the result
uses a vintage print style. The style menu overrides prompt wording and
regenerates from the prompt. Save manual edits before changing styles.

Ink uses line hatching attached to the surface. The browser reads the
optional `hatch` material with `angle` in degrees, `pitch` and `edge` in
scene units, `curve`, `seed`, and RGB triples for `ink` and `paper`. The
Python renderer can display the underlying monochrome tones without those
lines. Cut paper uses faceted shapes and attached shadow surfaces. Neon
adds luminous contours. Group transforms carry these extra shapes along.
Editing individual outline vertices may require updating the matching
contours. The base poses and proportions are shared between styles.

**Prompt lab** writes text for a wider range of subjects. Try “a blue vase on”
or “two cats and a sofa”. Select an alternative to change the relationship.
Save the plan to see counts, lookup choices and inferred details. This
tool does not add new objects to the poster renderer.

## Hosting and offline use

The entire site lives in `docs/`. No build step, API key, package install,
inference server or external font service is required. From the repository
root, serve it with a static HTTP server, for example

```sh
python3 -m http.server 3000 --directory docs
```

Open `http://localhost:3000/` for the poster maker or append `#prompts` for
Prompt lab. All URLs are relative, including fonts, the pattern table and
the prompt memory. Use a recent browser supporting ES modules and BigInt.

GitHub Pages serves the root of the `gh-pages` branch. Its files match
the `docs/` tree in `main`. Publish only that tree when updating the site.
The app makes no third-party requests. It keeps prompts and scene
edits in the current tab. Save any work before refreshing.

To export a double-clickable HTML file and a ZIP of the static folder,
run from `latent_programs/` with Python 3.11+ and the standard library.

```sh
python3 -m postcard.export_web /path/to/output
```

Open `postcard-studio.html` in a modern browser. It embeds every dependency
with an import map. The ZIP is for hosting and contains native ES modules.
The individual source files in the ZIP need HTTP when used as a site.

## Inspect or edit

Open **Prompt → JSON** below the poster. **All fields** shows the original
text, explicitly recognized constraints, program defaults, overrides, seed,
resolved values and scene groups. Subject buttons show a subset of the
current scene, including child groups. For example, the vase carries its
flower heads. Applying an edit changes those records while the original
prompt and plan remain available for comparison.

Open **Scene JSON** below the poster. In the Cape Lumen example, change
`groups.boat_1.shift` from `[0, 0]` to `[16, 0]` and click **Render edits**.
The boat moves right 16 scene units. Its hull, rigging and sails move
together. Change `surfaces.heading_title.text.value` to rename the poster.
The scene is the editable input. The original plan stays read-only, as does
the optional token grid. Generating again from the prompt resets scene edits.
Select a view and click **Save JSON** to export that view.

The [generator](../../docs/generator/index.mjs) reproduces the Python coastal
planner and scene builders with independent seeded streams. The other six
settings and the style controls are implemented in JavaScript. Use safe integer seeds.
The [renderer](../../docs/renderer.mjs) resolves a single surface ID at each
of four subpixel samples per pixel. Shading uses local coordinates. Text
uses the bundled Open Sans faces for coverage. Browser scan conversion,
font rasterization and seeded material noise differ from OpenCV, FreeType
and NumPy. The original coastal fixtures match exactly as parsed JSON.
For Cape Lumen at 1024 square, the Chromium result differed from Python's
direct render by an average absolute 3.48 levels per RGB channel out of 255.

This renderer implements the postcard subset, including nested group
transforms, smooth outlines, ramps, spots, grain and single-line titles in
parallelograms. It cannot replay every research scene. Unsupported features
include curved strokes in `marks`, contact shadows, cross-section profiles
and perspective text. Python remains the reference for those scenes.

The optional [codec](../../docs/codec.mjs) reads the same 256 patterns as
Python. A 256-pixel render exports the original 64 × 64 grid. Larger outputs
use a finer grid. A browser-rendered field can produce different tokens
from Python because the samples differ before encoding.

## Check

Run from the repository root with Node 20+ for the module tests. The browser
check also needs Python Playwright and Chromium. It serves the project under
a GitHub Pages style subpath on loopback, exercises the small-screen layout,
edits a title, verifies downloads and checks for third-party requests. With
`--standalone` it serves just the exported file and takes the browser offline
after loading it. The optional gallery writes each example in four styles
as a PNG, scene JSON and plan JSON and checks that group transforms agree.

```sh
node --test tests/*.test.mjs
python3 tests/postcard_browser.py --capture /tmp/studio --gallery /tmp/posters
python3 tests/postcard_browser.py --standalone /path/to/output/postcard-studio.html
```

[Asset credits](../../docs/CREDITS.txt) include font and data sources.
