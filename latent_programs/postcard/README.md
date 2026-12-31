# Coastal posters from a sentence

![Two samples from Cape Lumen and a different Starling Bay prompt](../run/postcard/preview.jpg)

> A vintage travel poster titled 'Cape Lumen' at sunset, with a red-striped lighthouse on the right, a sailboat on the left, and three gulls.

This is a small rule-based text planner. I wrote the vocabulary, layout
rules, colors and procedural object constructions. Given a sentence, the
program chooses parameters and writes an ordinary [scene](../SCENE_FORMAT.md).
It uses no reference images, saved object outlines, prompt-specific
lookup table, gradient descent or trained model for the direct render.
The optional compression path uses the existing shared codebook.
This experiment ran on a local CPU with zero Runpod spend.

[Run the browser version](WEB.md), edit scene JSON or download a PNG entirely on device. The [prompt lab](../promptcraft/README.md) also suggests descriptions for subjects outside this illustration vocabulary.

## Run

Use Python 3.10 or newer with NumPy, Pillow with FreeType, SciPy and
opencv-python-headless. Run from the directory containing codec.py.

```sh
python3 -m postcard.generate "A vintage travel poster titled 'Cape Lumen' at sunset, with a red-striped lighthouse on the right, a sailboat on the left, and three gulls." --seed 2 --out cape
python3 -m postcard.generate "A moonlit travel poster titled 'Starling Bay' with a cottage on the left, two sailboats on the right and no gulls." --seed 2 --out bay
python3 -m tabby.large cape/scene.json replay.png --size 1024
python3 -m unittest postcard.test_prompt
```

Each output directory holds the interpretation in `plan.json`, the complete
editable program in `scene.json`, and a direct 1024 × 1024 `image.png` by
default. Use `--size 256 --codec` for the [original token round trip](../run/postcard/decoded.png).
The renderer assigns one visible surface to each spatial sample. It needs
no input photograph for generating or replaying a scene.

## What resolves the missing information?

1. [The parser](plan.py) separates the quoted title from the rest of the
   sentence. The word “night” in a title cannot change the lighting.
   `explicit` records recognized attributes. `unparsed` lists unsupported
   words after removing common fillers.
2. Defaults fill open slots. The boat's sail is cream and the gulls are
   dark unless their colors are specified. Rules place the tower on land,
   put boats on open water and align the reflection with the light source.
   I chose to include a keeper's house, distant islands and foreground
   flowers. These are style conventions in this generator.
3. A seed resolves the remaining geometry. With seed 2 the tower stands at
   (188, 140), the sun at (59, 98) and the boat at (71, 203), all in a
   256-unit frame. Seed 24 changes the horizon, sun, coast and boat
   while retaining the same text constraints. Separate random streams for
   sky, water, rocks, rigging and birds keep changes local.
4. [The subject constructors](subjects.py) and [weather rules](weather.py)
   expand these choices into groups, surfaces and materials. The planner
   supplies derived objects. A scene file stores the resulting geometry.
   To change linked choices such as sun and reflection together, regenerate
   from the prompt and seed. A manual change to a single surface in the
   expanded JSON affects only that surface and visibility consequences.

| Example | Plan | Scene |
| --- | --- | --- |
| Cape Lumen, seed 2 | [Choices](../run/postcard/lumen.plan.json) | [JSON](../run/postcard/lumen.scene.json) |
| Same sentence, seed 24 | [Choices](../run/postcard/alternate.plan.json) | [JSON](../run/postcard/alternate.scene.json) |
| Starling Bay, seed 2 | [Choices](../run/postcard/bay.plan.json) | [JSON](../run/postcard/bay.scene.json) |

## Scope and checks

Use a quoted title after “titled” or “called”, a time of day (dawn, day,
sunset or night), one lighthouse or cottage, up to three sailboats and up
to five gulls. Use “on the left” or “on the right” after a subject,
and place the boats opposite the landmark. Supported colors are red, blue,
yellow, green, orange, black, white and teal. The color before the landmark
controls the lighthouse bands or cottage roof. State counts as small
integers or number words before the noun. This grammar does not interpret
arbitrary language. Unrecognized modifiers may be ignored. Check the plan.

[Tests](test_prompt.py) inspect visible surface IDs across eight Cape Lumen
seeds and check the requested count and side of each subject. Changing
“red-striped” to “blue-striped” changes six material surfaces making up
the two bands. In the 256-unit direct render, 392 pixels changed and none
lay outside those surfaces. These are checks of programmed behavior.
The template supplies the underlying composition and illustration style.
No held-out language understanding or concept learning is claimed.
