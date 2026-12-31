# Objects from scratch

![The camera, toucan, sailboat, taxi, bus and delivery truck rendered from codes](objects.png)

**The frozen decoder can render six recognizable, stylized objects from hand-written programs.** Each program emits ordinary bits for the existing 128 × 128 decoder. There are no reference images, fitted pixel targets, neural layers, or rendering operations after decoding. The pictures above are enlarged with nearest-neighbor display. Human authorship supplies the shapes, palette, placements, repetition and choice of learned IDs. This tests controllability. The object layouts do not come from training and these pictures are excluded from all benchmark submissions.

## One control isolates the learned patterns

![ID-only sailboat with zeroed and permuted controls](sailboat.png)

In the strictest program all 1,024 cells have the same 4 × 4 extent, RGB levels (1, 4, 7), two detail slots and gains (69, 69). Only IDs vary. The program uses 22 entries from the original 256-pattern dictionary. It consumes 42,320 bits in the unmodified tree format, including the redundant constant fields. A high contrast setting and the decoder's clipping make bright stripes stand out against a dark background.

- IDs 0 and 186 have opposite vertical edges. Adding them produces the subdued sky texture.
- Two copies of 166 reinforce horizontal stripes in the large sail. The smaller sail uses 43 for vertical stripes.
- Zeroing the gains leaves a single color. Permuting each ID via `(73 * id + 11) % 256` disrupts the rendering, but some silhouette remains because the spatial arrangement is hand-written.

This is the strongest evidence here that learned IDs can carry visible structure. It does not demonstrate the discovery of a sailboat concept. In the other five objects, base colors alone carry much of the silhouette.

## Four independent implementations

| Program | Mechanism |
|---|---|
| [Camera](camera.py) | The lens is a set of concentric bands on the tile grid. A hand-picked orientation table routes boundary tiles to learned edges. Texture IDs give the body a ribbed grip and metallic highlights. |
| [Toucan](bird.py) | Repeated diagonal primitives form wing feathers and foliage. A pair of details gives the eye its glint. Larger sky regions reuse brightness ramps. |
| [Sailboat](constant_object.py) | Both the flexible version and the stricter ID-only version hold base color fixed. The former can vary gain, slot count and tree depth. |
| [Vehicles](parts.py) | A taxi, double-decker bus and delivery truck reuse window, chassis and wheel procedures. Both 24 × 24 wheel regions decode identically on all three. |

The camera has three independent switches. Red leather changes 1,268 decoded pixels, amber glass 606 and the flash 1,024. Their pixel sets are disjoint. All eight combinations equal the sum of the selected pixel differences from the base. This locality follows from the authored design and tile boundaries.

## Try it offline

Run `python objects.py` in this directory and open `objects.html`. Select a program, try the controls, then click any tile for its bit offset, color levels, pattern IDs and gains. The browser contains the joint seed 410 dictionary and programs. It computes every preview from those data. Save a PNG or export the current bitstream as JSON. Use `python objects.py --program path/to/export.json --out sample.png` for a Python replay.

```python
import camera
from predict import library
from vocabulary import decode

bits = camera.program(red=True, amber=True, raised=True)
rgb = decode(bits, library("joint", 410), side=128)
```

`vocabulary.encode_tree` only serializes already chosen IDs, colors, gains and tree structure. No RGB-to-code function is invoked. Run `python -m unittest test_objects` to check program coverage, the ID-only constraints, independent edits and part reuse. With Playwright and Chromium installed, `python check_objects.py` checks all 14 browser decodes pixel-for-pixel against NumPy, the combined edit, the exported bits, the constant control and mobile width.
