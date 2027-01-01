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

## One reusable stripe rule

The [shared material](../SCENE_FORMAT.md#shared-stripes) predicts the
fraction of each sample inside a stripe. The renderer supplies the color
and the visible surface. A photo, a prompt or a person can supply the
binding. This is a programmed family of spatial rules. Inferring four
settings within that family leaves open the question of how to discover
the rule or choose where it belongs.

| Dark coat alone | One rule, 12 placements | Original 123 outlined patches |
| --- | --- | --- |
| ![Unmarked](../run/stripe_pattern/plain.png) | ![Repeating stripes](../run/stripe_pattern/shared.png) | ![Outlined patches](../run/stripe_pattern/outlined.png) |
| 12,646 bytes | 13,649 bytes | 58,300 bytes |
| Animal RGB MAE 54.37 | 57.49 | 18.56 |

The [scene](../run/stripe_pattern/scene.json) reuses the earlier rig, dark
base tones and 12 supplied coat locations from the same photo. In each
region the [estimator](primitive.py) removes a brightness plane, searches
the dominant periodic direction and spacing, then estimates phase and a
small bend. It sees at most 1,800 scalar observations in local coordinates.
The light tone is the pooled 90th percentile. The colored fraction is fixed
at 0.38. The renderer needs no photo. All sizes here use compact UTF-8 JSON
including all placements. The [comparison](../run/stripe_pattern/report.json)
uses the same mask and direct rendering before the codec. Marking overhead
fell from 45,654 to 1,003 bytes. The overly regular torso and abrupt changes
at the joints explain why that saving still leaves a poor reconstruction.

### Does it predict unseen structure?

- **Different measurements.** For eight synthetic patterns, infer placement
  from binary probes in a disk or a noisy, shaded raster in a rectangle.
  Predict membership at points in a disjoint triangle. The three domains
  share a coordinate frame. Mean accuracy was 96.8% and 95.7%, versus
  62.8% for always predicting the base and about 24.6% after shifting
  phase half a cycle. These are known-family controls. [Scores](../run/stripe_pattern/transfer.json)
- **Hidden regions.** Hide 6-unit square tiles where the column plus twice
  the row is divisible by four. Infer placement on the remaining samples.
  Fit a brightness plane with and without stripe contrast, then compare
  absolute errors on the hidden tiles. A stronger control interpolates the
  16 closest observed samples by inverse distance. Its stripe variant
  removes the fitted term before interpolation and restores it at the query.
  The initial estimator centers bands on positive contrast. Masks and frames
  are supplied and may already contain information about hidden geometry.
- **Actual photographs.** On the zebra rig, stripes improved on the plane
  in 6 of 12 regions and on local interpolation in 4 of 12. Mean local
  error changed from 38.50 to 37.95, with each region weighted equally.
  In the [80 gallery anchors](../run/stripe_pattern/gallery.json), one
  training example per word from the [previous study](../partfirst/photos/PROTOCOL.md),
  the improvements were 60/80 and 2/80 respectively. Mean local error rose
  from 17.98 to 18.92. The 80 crops share 79 photo IDs. There are no
  independent ground-truth stripe labels.
- **Polarity check.** In [paired postcards](../run/stripe_pattern/postcards.json)
  the mask and local coordinates of an apple, mug, vase, fish or rocket
  were supplied for seeds 2, 17 and 83. Repeat each with the material
  disabled, holding geometry and lighting fixed. Stripes improved local
  prediction on 12/15 striped inputs and 1/15 controls. All three dark
  striped rockets failed. After seeing this, we tried a second contrast
  fit half a period away and chose by training residual. The same check
  then passed 15/15 striped and 0/15 plain inputs. On the 80 photo crops,
  only 4 benefited and mean error remained worse at 18.86. This follow-up
  is exploratory. Automatic assignment stays off.

Run from `latent_programs/` on CPU. The first two commands use the
verified JPEG at `cache/quality/75778.jpg`. The gallery uses the cached
six photo shards and weak masks from the earlier study. The synthetic
checks require no photos. No gradient training or paid jobs were used.

```sh
export OPENBLAS_NUM_THREADS=1
python3 -m stripes.primitive
python3 -m stripes.transfer
python3 -m stripes.gallery
python3 -m stripes.postcards
python3 -m unittest stripes.test_primitive
```
