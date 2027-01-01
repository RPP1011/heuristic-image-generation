# Scene programs and decoder tokens

Use the **scene program** to move a part, change a surface, or author a new
image. Use **tokens** to replay the exact decoded pixels. Both files are
JSON. They enter the pipeline at different points.

| Data | Contents | Consumer |
| --- | --- | --- |
| Scene program `p` | Named `groups` and `surfaces` for one view | [Scene renderer and compiler](tabby/program.py) |
| Quantized latent `z` | A single `tokens` array of shape 64 × 64 × 5 | [Decoder](confluence/code.py) |
| Shared weights `W` | 256 learned detail patterns in [run/book.npy](run/book.npy) | [Encoder and decoder](codec.py) |

You can write a complete program without training a model or supplying a
photo. `signal(p)` already produces a 256 × 256 RGB image using geometry and
appearance alone. `compile_scene(p)` encodes that image into `z` with the
shared codebook. `decode(z)` uses the same book to reconstruct pixels.
Names, attachment links and pivots are lost in quantization. Keep the
program if you want to edit it later.

## Make an arrow and turn it

Save this as `arrow.json`. The red point belongs to a child of the shaft's
group. Rotating the shaft should carry the point with it while the paper
stays fixed.

```json
{
  "groups": {
    "page": {"pivot": [128, 128]},
    "arrow": {"parent": "page", "pivot": [128, 128], "turn_deg": 0},
    "tip": {"parent": "arrow", "pivot": [184, 128]}
  },
  "surfaces": {
    "paper": {
      "parent": "page", "depth": 1,
      "outline": [-1, -1, 257, -1, 257, 257, -1, 257],
      "tilt": false, "tone": {"base": [247, 241, 220]}
    },
    "shaft": {
      "parent": "arrow", "depth": 2,
      "outline": [112, 122, 188, 122, 188, 134, 112, 134],
      "tilt": false, "tone": {"base": [32, 57, 79]}
    },
    "point": {
      "parent": "tip", "depth": 3,
      "outline": [184, 112, 212, 128, 184, 144],
      "tilt": false, "tone": {"base": [214, 55, 39]}
    }
  }
}
```

Save this as `turn.json`. A patch maps slash-separated dictionary paths
to replacement values. Paths start at the top level without a leading
slash. Keys must already exist, even for fields with defaults. Replace
a whole array such as `[dx, dy]` in one operation.

```json
{"groups/arrow/turn_deg": 90}
```

Run from `latent_programs/` with NumPy, Pillow, SciPy and
`opencv-python-headless` installed.

```sh
python3 -m tabby.program arrow.json right.png
python3 -m tabby.program arrow.json up.png --patch turn.json \
  --save-scene up.json --tokens up.tokens.json
python3 -m one_to_one.replay up.tokens.json replay.png
cmp up.png replay.png
```

The point moves from the right edge of the shaft to the top. The last
command should produce no output. Token replay needs only NumPy, Pillow,
the decoder code and the matching book. It reads neither the scene nor
a source photograph.

## Geometry and visibility

- Coordinates use a 256 × 256 frame with the origin at the top left,
  positive x rightwards and positive y downwards. The optional `units`
  string is descriptive. All pivots and geometry share the same unposed
  frame, including child groups.
- Each group needs a `pivot` pair. An omitted or null `parent` makes a
  root. Use an acyclic chain of group names. For each group, scale
  uniformly about the pivot (`scale`, default 1), rotate counterclockwise
  (`turn_deg`, default 0), then translate (`shift`, default `[0, 0]`).
  Use positive scales. Apply child transforms first, then each ancestor.
- Each surface names a `parent` group and supplies a unique numeric
  `depth` and a closed `outline` as flat x, y pairs. Give at least three
  vertices. Straight edges are the default. `smooth: true` interpolates a
  closed Catmull–Rom curve. The largest depth wins at each spatial sample,
  independently of JSON key order. A parent group does not clip its children.
- Cover the entire view, including after edits. The renderer samples twice
  per axis, shades the single visible surface at each sample in its own rest
  coordinates, clips to 0–255, then averages four samples per pixel.

## Surface appearance

For ordinary surfaces, `tone.base` is an RGB triple in 0–255 units. Every
enabled feature needs a matching signed RGB triple under `tone`. The
renderer multiplies each triple by its feature value and sums the results.
Use distinct feature names. To supply only `tone.base`, set **`"tilt": false`** and omit the other features.

| Field | Meaning | Additional `tone` keys |
| --- | --- | --- |
| `tilt` (default false for text, true otherwise) | Linear shading in centered coordinates `u, v`, divided by outline width and height, each at least one pixel | `across`, `down` |
| `rounded` (default false) | Quadratic shading in `u², v², uv` | `bend_x`, `bend_y`, `twist` |
| `light` | Named elliptical Gaussians, each `[cx, cy, sigma_x, sigma_y]` with optional fifth angle in degrees | One per spot |
| `marks` | Named strokes, each `[sigma, x0, y0, x1, y1, ...]`. The contribution falls off as a Gaussian with distance from the curve. | One per stroke |
| `shadow_from` | Name of a group casting a distance-based shadow from its visible footprint, including descendants. The caster may set `shadow_offset` in pixels. | `contact`, usually negative |
| `grain` | Seeded material noise as `[strength, scale, angle_deg, aspect, seed]`. Use `--smooth` to remove grain. | None |

For a strip with a varying cross section, see `surfaces.ledge` in the
[tabby scene](run/tabby/scene.json). In this mode `section` replaces the
ordinary tone calculation. Supply `axis` with `center_px`, `span_px`,
`slope` and `width_change`. The [profile functions](sill/program.py)
interpolate stops in increasing `offset_px` order. Each stop has `name`,
`rgb` and `rgb_change` along the axis. Supply `shade` with stop names in
`on`, an `interval_px` relative to the axis center's x coordinate,
`transition_px` and `drop`. Set `drop` to zero for no darkening.

## Shared stripes

One entry under `patterns` describes a repeat. Attach it to an existing
group or surface. For example, add this top-level field to a scene.

```json
{
  "patterns": {
    "fabric": {"type": "stripes", "color": [246, 238, 214], "pitch": 12, "duty": 0.36}
  }
}
```

- Set `"pattern": "fabric"` on a group to span all its ordinary surfaces.
  The stripes line up across pieces in their rest positions and follow
  each piece when it moves, rotates or scales. No new geometry is added.
- Set `"pattern": {"use": "fabric", "angle": 80, "pitch": 7, "bend": 0.1}`
  on a single surface to give it independent placement. A surface binding
  uses the pivot of its immediate parent. A group binding uses its own
  pivot. The closest binding wins. Use `"pattern": null` to opt out.
- Required `color` replaces the base RGB inside the bands, preserving
  shading and grain. Required `pitch` is the distance between bands in
  scene units. The colored fraction `duty` lies strictly between 0 and 1
  and defaults to 0.5. Share color and duty through the definition.
- The placement fields are `pitch`, `angle` (counterclockwise degrees from
  horizontal), `phase` (cycles) and `bend` (sinusoidal displacement in pitch
  units with wavelength four pitches). The last three default to zero.
  At phase zero the pivot lies on a stripe centerline.

The [browser](../docs/patterns.mjs) and [Python](tabby/patterns.py)
evaluate the same pattern on the winning sample before compression. The
Python-only `section` mode has no base color and cannot take a pattern.
See [the zebra experiment](stripes/README.md#one-reusable-stripe-rule)
for a fitted scene and its limitations.

## Editable text

Add a named entry under `surfaces` with a `text` object. For example, the
[lettered bus](run/lettering/bus.json) contains this entry, replacing the
approximate stroke and small color patches of the original badge.

```json
{
  "maker": {
    "parent": "plate",
    "depth": 16.5,
    "outline": [50, 186.7, 85.7, 192.7, 83.7, 203.4, 47.8, 197.1],
    "text": {"value": "LEYLAND", "font": "sans-bold", "fit": "stretch", "arch": 0.35},
    "tone": {"base": [32, 23, 17]}
  }
}
```

The four corners run clockwise from the local top left, then top right,
bottom right and bottom left. Use a convex frame with straight edges.
Resize it to change type size, skew it to follow perspective, or rotate
its parent group. Only glyphs claim samples at the given depth. Spaces
and the holes in letters reveal the surfaces behind them. Text shares
the usual shading, material, visibility and shadow calculations.
The decoder still sees only a single token grid.

| Key inside `text` | Meaning |
| --- | --- |
| `value` | Required string. Use `\n` for explicit breaks. An empty string hides the label. |
| `font` | `sans` (default) or `sans-bold` from the bundled Open Sans family. |
| `align` | `left`, `center` (default) or `right` for lines and horizontal placement. |
| `fit` | `contain` (default) keeps the block's proportions and centers it vertically. `stretch` fills the frame. |
| `arch` | Fraction of frame height reserved for curvature, strictly between −1 and 1. Positive raises the middle. Zero is flat. |

To change just the wording, save the following as a patch or use
[rename.patch.json](run/lettering/rename.patch.json).

```json
{"surfaces/maker/text/value": "COASTAL"}
```

```sh
python3 -m tabby.large run/lettering/bus.json bus.png --size 1024
python3 -m tabby.large run/lettering/bus.json renamed.png --patch run/lettering/rename.patch.json
python3 -m tabby.program run/lettering/scene.json sign.png --tokens sign.tokens.json
python3 -m tabby.large run/lettering/scene.json cafe.png --patch run/lettering/sign.patch.json
```

The [road sign](run/lettering/scene.json) is a standalone example with
three text objects. Text uses Pillow with FreeType and the
[bundled fonts](tabby/fonts/NOTICE.txt). Allow up to 512 characters and
16 lines per surface. The implementation uses basic left-to-right layout
and reports missing characters explicitly. It does not wrap automatically.
Small lettering can lose strokes at 256 × 256. Use the larger direct
render for fine type.

## Read a token

`z` has exactly one key. `tokens[y][x]` describes the 4 × 4 block starting
at pixel `(4x, 4y)` using five integers `[r, g, b, pattern, gain]`.
The RGB indices range from 0 to 31, the pattern from 0 to 255 and the
gain index from 0 to 15. The decoder scales the base color by 255/31 and
adds the selected pattern times `codec.GAIN[gain]` equally to all channels.
It clips and rounds the result. Gain index 0 yields a flat block.

A surface edit can affect other pixels in the same block through encoding.
A moving shadow can also affect other blocks. Changing a token directly
can only affect its own block. See [token replay](one_to_one/README.md) for
an example and [the zebra inspector](stripes/README.md) for a way to
compare both sides of the codec.

## Try a real edit

In the [zebra program](run/stripes/scene.json), `groups.neck.pivot` is
`[157, 108]` and `groups.head.parent` is `"neck"`. The following edit raises
the neck and carries the head, ears, muzzle and mane with it.

```sh
python3 -m tabby.program run/stripes/scene.json raised.png \
  --patch run/stripes/raise.patch.json
cmp raised.png run/stripes/raise.png
```

The [cat](tabby/README.md) and [zebra](stripes/README.md) examples use
supplied geometry and fitted appearance. Every saved outline and color is
part of the cost of describing that view. The hierarchy shows which edits
the author enabled. A separate test on new instances would be needed to
establish learned part structure or generation from text.

## Render at a different resolution

The scene still spans 256 coordinate units per side. The following
commands evaluate the same outlines, marks, shadows and materials at
1024 × 1024, with four spatial samples per output pixel.

```sh
python3 -m tabby.large run/stripes/scene.json direct.png --size 1024
python3 -m tabby.large run/stripes/scene.json coded.png --size 1024 --codec
```

The direct path rounds the scene's RGB field to bytes. It needs no codebook.
The optional codec path uses the same book and 4 × 4 expansion across
one 256 × 256 grid. Use a multiple of four for this path. The original
`confluence.code.decode` interface still accepts only the 64 × 64 grid.
The larger grid is handled in [tabby/large.py](tabby/large.py).
Both commands accept `--patch`. They sample the geometry again, so a
low-resolution render is never used as an input. More samples resolve
edges but cannot restore missing marks or hidden surfaces.

[Five more examples](folio/README.md) include a moving hand, a garnish,
a paint change, a gull on a rail and a wall clock.
