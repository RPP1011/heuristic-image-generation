# Zebra in a field

[Reconstruction](../run/stripes/zebra.png) · [Scene program](../run/stripes/scene.json) · [Checks](../run/stripes/report.json) · [Soft markings](../run/stripes/soft.png)

This tests the sleeping [tabby](../tabby/README.md) renderer on a grazing
zebra. The target is COCO train2017 image 000000075778.jpg, cropped to
columns 136 through 562 and all 427 rows. This photo was used in earlier
experiments. It is an in-sample reconstruction. There is one view and one
animal. No new weights were trained and there was no gradient descent or
Runpod usage.

## Replay and edit

Run from latent_programs with NumPy, Pillow, OpenCV and SciPy installed.
The first command compiles named parts into tokens and decodes them.
The second one decodes the tokens independently. No source image is needed.

```sh
python3 -m tabby.program run/stripes/scene.json zebra.png --tokens tokens.json
python3 -m one_to_one.replay tokens.json replay.png
python3 -m tabby.program run/stripes/scene.json raised.png --patch run/stripes/raise.patch.json
python3 -m stripes.check
python3 -m stripes.trace trace.html
```

The offline inspector shows the scene before compression, the decoded image,
the contributing surfaces, and the actual token at each block. The JSON
scene is an input to a procedural renderer. The renderer determines one
visible surface per sample and computes a single color field. The encoder
reduces that field to 64 × 64 tokens of five integers each. The original
decoder expands those tokens using the shared book. It gets no part labels.
There are no image layers to paste together during or after decoding.

## Fitting

To repeat the fit, run `python3 -m stripes.fit path/to/000000075778.jpg`
and `python3 -m stripes.check path/to/000000075778.jpg`. The source digest
is checked. I supplied the hierarchy, outlines, joints, light placements,
material choices and initial stroke guides in geometry.json. Both trials
use the same 23 groups and base surfaces. Soft markings use the tabby
path search and linear color solve. The alternative estimates two local
brightness levels inside the animal. It simplifies the boundaries of light
regions into 123 polygons attached to the moving body parts. Some bands
join, and some narrow ones disappear. Both trials calibrate contrast per
coat region. Every fitted polygon and tone is in the saved program.

| Representation | Scene bytes | RGB MAE on animal | Full view MAE |
| --- | ---: | ---: | ---: |
| Soft markings | 56,448 | 34.83 | 24.83 |
| Outlined markings before compression | 78,481 | 18.56 | 19.85 |
| Outlined markings decoded | 78,481 | 20.81 | 19.88 |
| Original photo through codec alone | — | 12.82 | 10.82 |

Errors use a 0–255 scale and the same 23,250 animal pixels for both fits.
The richer program costs more space. The photo round trip measures codec
loss separately. It supplies no data to the scene decoder.

The edits [raise the neck](../run/stripes/raise.png),
[turn a hind leg](../run/stripes/leg.png) and
[hide a stripe](../run/stripes/hide.png). No pixels change outside the
touched 4 × 4 cells. The geometry describes one fixed view. Shadows on the grass stay put,
and lifting the neck exposes geometry that was hidden in the reference.
These labels can supply synthetic supervision. Generalization to a new
animal or to an unconstrained text prompt remains untested.
