# Finding small cars and their windows

[Automatic audit](../run/shared_vocab/sprig.json) · [Scoring](COVERAGE.md) · [Previous results](GAIT.md)

The structural encoder now finds **25 of 1,264 cars**, up from 14. The added rule produced 26 new car outlines in 25 photos. Eleven passed both tests, 15 failed at least one. None of the 11 came from the original 35 or the 26 lowest-coverage photos.

## What counted

Each prediction must have the correct category. The box and visible mask are matched separately, one to one, at intersection over union of at least 0.50. A joint hit requires the same prediction to claim the same instance in both assignments. The last column repeats scoring after rounding the latent to its integer grid.

| Automatic test | Previous | Current | Recall | Precision | Saved JSON |
| --- | ---: | ---: | ---: | ---: | ---: |
| Box | 1,728 | 1,741 | 5.26% | 64.05% | 1,731 |
| Visible mask | 1,566 | 1,577 | 4.77% | 58.02% | 1,568 |
| Both | 1,453 | 1,464 | 4.43% | 53.86% | 1,454 |

There are 33,078 non-crowd targets and 2,718 predictions across 4,932 photos. Joint precision fell from 53.97%. There are 31,614 missed instances and 1,254 unmatched predictions. Only 1,104 photos have a joint hit. Of these, 89 have all annotated individuals matched with no extras. In all, 1,757 photos have no visible name, including background and part names.

The original 35 photos remain at 42 of 240 joint hits. The previous queue's first 26 photos have zero of 735. Supplemental matches remain at 44 of 441 regions. Of 331 crowd groups, 74 overlap a prediction and two have at least half their area covered. Overlap cannot certify correct group interpretation. Unannotated subjects, structural parts and backgrounds remain open.

## Where the search fails

The [diagnostic](audit_motorcar.py) uses the same RGB proposals as the detector. Separately, it places a single shared outline inside each correct box, removes other layers, and scores that outline against that target. This intervention supplies location, size and aspect ratio. It measures the best case for a simplified scene. Its results never enter the encoder or the automatic count.

| Cars | Targets | Raw boxes that match | After the first body check | Corrected boxes and shared outline, joint | Automatic joint, all rules |
| --- | ---: | ---: | ---: | ---: | ---: |
| All photos | 1,264 | 236 | 120 | 1,063 | 25 |
| Lowest 26 | 23 | 2 | 0 | 18 | 0 |
| Original 35 | 1 | 1 | 0 | 1 | 1 |

The earlier detector still finds the one car in the original 35. The main limitation of the new search is finding candidates. At the working resolution 474 cars are narrower than 13 pixels, the smallest template width. In the 26 hardest photos, allowing up to 288, 448 and 640 pixels on the long side reached two cars at each resolution, five distinct targets when pooled. Only one passed the first body check and none survived selection. Some source files are already small. The runtime keeps the 288 pixel limit.

A dark contact edge by itself reached four of those 23 cars, but none of the top 100 proposals across the 26 photos were matches. Giving that cue more weight in the first search reduced the number of usable boxes from 46 to 30 across 721 development photos. It is now a secondary measurement.

## How the rule works

The [RGB search](motorcar_shape.py) compares two profiles with a field of signed and oriented intensity changes at 14 widths. It retains up to ten peaks for each view. A threshold vote combines changes across the cabin, side edges, lower body and the region underneath. Nearby shifts and scales must give a consistent fit. A second set of checks measures contrast and symmetry around the contact region. The context score comes from the earlier [street search](lineup_shape.py). These scores are evidence for a rule, not calibrated probabilities.

The final outline also needs a peak at the corresponding location in a horizontally reversed search. A candidate already covered by another vehicle is skipped. If two horizontal transitions and two side boundaries enclose possible glass, a window pane is linked to the car. The evidence cannot reliably distinguish a side window from a front windshield.

Two reviewers independently checked enlarged RGB regions around all 26 new predictions. Both saw a passenger car in 17 and a different object in seven. One pickup was ambiguous and another candidate was obscured by chairs. The reviewers agreed that three of four glass regions were plausible. In 53315 the search mistook a cake decoration for a car with a window. In 95850 the proposal surrounds several motorcycles. In 90237 two cars are present but neither proposed mask passed. These reviews have no effect on recall or precision.

## What transferred

Three reviewers surveyed separate batches of 1,100 photos and marked 402 candidate cars in 195 photos. The [offline fitting data](../run/shared_vocab/motorcar_marks.json) contain 300 of those marks and 11 additional, non-overlapping marks from the earlier RGB survey. The other 102 were set aside. The normalized rows hold left, top, right, bottom and an approximate view. The fitter separates the two profiles by measured aspect ratio. Photo keys connect offline measurements to their source frames. Inference only receives pixels and [shared parameters](../run/shared_vocab/motorcar_votes.json).

| Photos | Count | Added predictions | New joint hits |
| --- | ---: | ---: | ---: |
| Fitting | 2,640 | 18 | 9 |
| Tuning | 660 | 5 | 1 |
| Reserved for the first score | 1,571 | 3 | 1 |
| Original and priority | 61 | 0 | 0 |

On the first evaluation, only one of four additions in the reserved pool passed both tests. On the full inventory the first pass gained 12 joint hits. A regression test exposed a blur crossing the edges of adjacent candidate patches. Reflecting each patch independently and refitting brought the gain to 11. Requiring the reversed peak and support around the final outline then removed four errors without losing a joint match. The reserved subset had already been scored by that point and earlier experiments used these photos. Treat the final numbers as development measurements.

## Independent checks

The automatic car and pane coordinates agreed between the ordinary encoder and the audit on all 18 example photos, including photos without car predictions. Eight entire latents were identical. Differences elsewhere include plant and canopy detections. The table above measures the structural audit path. It does not score the ordinary encoder's additional catalog matches.

Fresh searches reproduced the initial proposals on all 4,932 frames. Every surviving candidate was replayed after the additional checks. Fresh integrated replays matched the recorded latent in all three modes on 86 photos covering every change, all 35 original photos and the 26 priority photos. The new detector emitted no cars on 240 controls made of flat fields, bands, checkerboards, rings, random noise or shuffled pixels.

## Reproduce and edit

Run the following commands from the latent_programs directory. The [offline fit](measure_motorcar.py) needs the local photographs, the reviewed boxes and scikit-learn. The audit needs the earlier and current score folders. The detector evaluates exported rules without scikit-learn.

```sh
OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 python3 -B -m shared_vocab.measure_motorcar /tmp/vehicle-votes.json --jobs 2
cmp /tmp/vehicle-votes.json run/shared_vocab/motorcar_votes.json
python3 -B -m unittest shared_vocab.test_motorcar_shape
python3 -B -m shared_vocab.audit_motorcar /workspace/selection/gait /workspace/selection/sprig
```

This is the automatic structural latent for 93332. Moving the car carries the window along and leaves the ground fixed. The people and flying disc are still missing.

```python
from shared_vocab.library import Library
lib = Library()
z = {"vocabulary": "20dab11d4985b375", "instances": [], "structure": {"pieces": [
    {"form": "clay", "role": "ground",
     "outline": [0,130,37,126,73,125,110,123,146,122,183,120,219,115,256,114,256,224,0,224]},
    {"form": "metal", "role": "car",
     "outline": [218,148,220,137,224,130,229,128,244,128,248,131,252,138,253,148,251,153,221,153]},
    {"form": "panel", "role": "window_pane", "parent": 1,
     "outline": [225,132,237,132,238,137,224,137]}
]}}
before = lib.expand(z)
after = lib.expand(lib.edit(z, "car", move=[-76, 0]))
```
