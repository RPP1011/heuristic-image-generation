# Supervised full-frame image encoder

This page documents the frozen six-class study. Run it explicitly with `--legacy` or supply a model with `--model`. The automatic [shared vocabulary](../shared_vocab/README.md) photo encoder has been removed.

Give the legacy encoder a still photo. It picks one of six subject families, places that family's editable parts, fits material coefficients to visible regions and compiles the resulting scene with the existing tabby renderer. It runs on CPU. The six families are bird, airplane, pizza, clock, giraffe and laptop. Every input gets one of those labels, even when none is present.

## Try it

From `latent_programs/` with Python, NumPy, SciPy, Pillow and OpenCV installed, run

```sh
export OPENBLAS_NUM_THREADS=1
python3 -B -m semantic_fit.encode --legacy /path/to/photo.jpg /tmp/new-encoding
```

Use a fresh output directory. Read `decisions.json` for the six signed linear scores, pose search result and geometric evidence. The scores are uncalibrated. The fit score describes the initial search before any edge correction. The final pivots, outlines, material coefficients and parent bindings live in `scene.json`. `tokens.json` contains the complete 64 × 64 × 5 integer grid. The decoder takes this grid and the fixed `run/book.npy` to produce `decoded.png`. Both subject and setting use the same visibility pass. Playback never needs a photo.

To rotate a predicted head, use this snippet on an encoding containing that group.

```python
import json
from pathlib import Path
from PIL import Image
from tabby.program import edited, render

scene = json.loads(Path("/tmp/new-encoding/scene.json").read_bytes())
moved = edited(scene, {"groups/head/turn_deg": -14})
Image.fromarray(render(moved)).save("/tmp/turned.png")
```

## What was learned and what was specified

* I wrote structural guides for 23 complete COCO train2017 photos and reused the existing shorebird guide. The 24 teacher scenes contain explicit polygons, named groups, attachment choices, pivots, marks and depth. The latent-reconstruction skill fits the tone basis and guided mark paths and checks an edit. [The guides](guides.py) are supervision. The RGB prediction path reads the learned weights and takes no guide, filename, mask of the subject, caption or bounding box.
* [Geometry training](learn.py) aligns mirror orientations, votes on parents and pools corresponding polygon vertices. A role forest learns from teacher visibility at 128 square. It does not receive pixel coordinates. The resulting graphs carry most of the hierarchy. A matching parent link alone gives little evidence of discovering a concept.
* [Recognition](recognize.py) fits two regularized linear classifiers over full-frame texture, palette, contrast and edge direction. Their coefficients combine into a single map. The added 161 reviewed subject labels supply no part geometry. No neural model, pretrained feature extractor or gradient descent was used.
* [Placement](encode.py) scores translation, size, aspect and reflection using the role fields and support just outside the object. [Geometric rules](landmarks.py) can replace a pose when an isolated edge component gives stronger support. They can also detect a dark eye, trace a bill and two narrow supports on birds, or fit a clock rim and radial marks. These last rules are programmed. They depend on the family and can mistake a reflection for a leg or a second hand for a minute hand.
* [Shape sharing](shapes.py) matches outlines by affine fit across all subjects without looking at their names. Six polygons account for 85 of the 105 surfaces in the saved model. The other 20 keep separate outlines. Each shared use stores a shape index and six transform coefficients. The maximum coordinate discrepancy after expansion was 0.00053 of a subject dimension. This saves geometry in shared encoder weights. The emitted scene JSON still expands every surface so each instance can be edited independently.
* The two v2 model files total 296,551 bytes. The fixed decoder book adds 16,512 bytes. The 24 manual scene files total 214,756 bytes. The 42 v2 scene files total 300,139 bytes. Those scene sizes exclude token grids, measurements and renders. Auxiliary attachment weights and experimental regressors do not run in this encoder.

## Results

The [protocol](PROTOCOL.md) separates the selected development photos from the later 18-photo audit. All six classes are known. Development uses four out-of-fold predictions per family. Only 18 structural records enter each training fold. Design and model selection used these photos, so the development scores are exploratory.

| Development method | Subject correct | Subject IoU | Placed F1 | Soft F1 |
| --- | ---: | ---: | ---: | ---: |
| First encoder | 14/24 | .373 | .263 | .158 |
| Change recognition alone | 21/24 | .500 | .369 | .214 |
| Change geometry alone | 14/24 | .438 | .293 | .201 |
| Both changes | 21/24 | .610 | .459 | .302 |
| New recognition with fixed pose | 21/24 | .434 | .244 | .158 |
| Correct label supplied to v2 | 24/24 | .691 | .548 | .359 |

The combined linear classifier got 13/24 without the extra labels. Placed F1 counts a matching group name and parent when the predicted subtree box overlaps the manual subtree box by at least 0.30 intersection over union. Soft F1 credits the actual overlap instead. Both divide each photo's sum by the mean of the predicted and target group counts and then average over photos. The root counts. Boxes use outline control points. Numbered toppings are compared by their assigned names, which can penalize equivalent permutations. The bootstrap interval for v2 soft F1 gain over its fixed pose was .091 to .196. This resamples whole photos within families and excludes model selection uncertainty.

| New photos with hand-marked subject boxes | Subject correct | IoU when correct | IoU with misses scored zero | Correct and IoU ≥ .50 |
| --- | ---: | ---: | ---: | ---: |
| First encoder | 10/18 | .439 | .244 | 2/18 |
| Second encoder | 14/18 | .521 | .405 | 6/18 |

These are three deliberately selected photos per category, available as 160-square full frames including padding. They have no part annotations. Seven recognition errors were corrected and three new ones introduced. V2 missed all three giraffes, which v1 recognized. All three test clocks passed the location threshold, while none of the three test birds did. One laptop measured .50004, so a small annotation change could affect the count. The images remain coarse. A correct label or box does not imply accurate pose, background or fine features.

* **Shorebird 40971** was omitted from its prediction fold. Bill overlap increased from .07 to .89 and eye overlap from .41 to .69. The separate foot was missed. A −14 degree head turn changed 987 pixels, all within affected codec blocks. The eye and bill moved while the wing and leg transforms stayed fixed. In contrast, bird 29853 had no correctly placed relation at the .30 threshold.
* **Class balance** was tested after the audit on the auxiliary set. In four-fold recognition checks the default fit got 115/161 and equal family weighting got 110/161. Both got 2/5 giraffes. Weighting did not resolve that failure.
* **Transfer of subject extent** was tested after the audit using 30 additional manual boxes on label-only photos. Leaving the whole family out of box training gave .404 mean IoU from the other 20 teachers versus .442 for their mean box. Including the other 25 boxes gave .440 versus .441 for their mean. Removing explicit position and scale features gave .413. This experiment stays separate. A label-supplied family model got .486, with access to the corresponding family's structural training records.
* **Attachment transfer** is a separate diagnostic on already grouped surfaces with the links, class names, depth, pivots and inherited geometry erased from input features. On 133 eligible links, nearest center recovered 40, smallest enclosing box with a nearest fallback 98 and a family-held-out forest 87. A post-hoc containment rule with a forest fallback recovered 115 and transferred to 19/27 links on the older cat and zebra scenes. The RGB encoder still relies on supervised graphs.

## Reproduce from the repository

The inference archive includes the v2 weights, decoder and source. The evidence archive uses paths relative to `run/semantic_fit/`. The development predictions are under `v2/predictions/`, the separate test under `v2/audit/`, and manual records under `teachers/`. Use the full repository for retraining and reproducing the previous animal comparison.

The input lists and SHA-256 digests are in `roster.json`, `sources.json`, `pool.json` and `frame_hashes.json`. The 24 selected JPEGs require 3,465,860 bytes. Reuse the existing caches or supply a local directory of matching COCO train2017 JPEGs. The preparation commands accept short IDs and zero-padded 12-digit names. Only the selected inputs are read and no downloads are started. The auxiliary frames preserve aspect ratio and use rectangular padding masks. They are verified against the prior full-frame cache. Original photos are excluded from both archives.

Training also requires scikit-learn. Tested with NumPy 2.3.5, SciPy 1.17.0, OpenCV 5.1.0, Pillow 13.0.0 and scikit-learn 1.8.0. The old archive fallback in `sources` requires PyArrow only if using local parquet shards. Run in a separate checkout to regenerate study outputs.

```sh
export OPENBLAS_NUM_THREADS=1
python3 -B -m semantic_fit.sources --folder /path/to/train2017
python3 -B -m semantic_fit.frames --folder /path/to/train2017
python3 -B -m semantic_fit.guides
python3 -B -m semantic_fit.teachers
python3 -B -m semantic_fit.learn
python3 -B -m semantic_fit.folds
python3 -B -m semantic_fit.evaluate
python3 -B -m semantic_fit.attachment
python3 -B -m semantic_fit.transfer
python3 -B -m semantic_fit.recognize
python3 -B -m semantic_fit.second
python3 -B -m semantic_fit.audit
python3 -B -m semantic_fit.balance
python3 -B -m semantic_fit.extent
python3 -B -m unittest semantic_fit.test_encoder semantic_fit.test_second
```

The default inference model uses all 24 structural teachers and 161 auxiliary labels. To reproduce the shorebird development example after rebuilding the folds, pass `--model cache/semantic/v2-fold-0` to the encoder. The default model has seen that photo.
