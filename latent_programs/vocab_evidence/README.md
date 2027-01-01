# Rule-based whole-image labels

`rank` runs the [shared RGB encoder](../shared_vocab/observe.py). A label must have a localized catalog match or a part recognized by [geometry and contact rules](../shared_vocab/room_rules.py). An image without supported names returns an empty mapping. Placement runs first. Ranking never feeds back into placement.

```python
from vocab_evidence import rank

labels = rank(rgb_uint8)
```

The score is the fraction of the unpadded image covered by the union of a label’s accepted footprints. Catalog matches contribute detection boxes. Structural parts contribute the visible portions of their fitted polygons. A parent includes its descendants, so fractions can overlap. A large wall can outrank a small object even if the small object is easier to recognize. Use these fractions to sort by extent only.

For a trace, run `python3 -B -m shared_vocab encode image.jpg out --evidence` from `latent_programs/`. Look in `decisions.json` under `global_evidence.labels` for fraction, uncertainty flag and source paths. Inspect `source.json` for the rules and their measurements. No per-image annotations or classifier weights are needed by this path. The catalog and codebook are still shared assets.

## Historical 57-label experiment

The remaining sections describe the archived ridge classifier. To reproduce its old scores in the research checkout, import `rank` from `vocab_evidence.legacy`. The runtime bundle excludes the module and weights. The old scores used signed evidence and could assign names to a blank image.

The 847 KiB [model](../run/vocab_evidence/model.npz) contains a PCA basis,
80 cluster centers, feature normalization statistics, shared names and a
3,848 × 57 linear map. There are no source images, masks or per-example
feature vectors in the model. A fixed 112 × 112 view retains the whole frame
after stripping the legacy image exporter's exact constant padding.
Two ridge fits use pooled layout, color, gradients and texture statistics
(1,288 features) and aggregated dense RootSIFT residuals (2,560 features).
Each contributes half the final score. Both the descriptor dictionary and
the regressions fit only on the training partition.

## Held-out observations

Of 2,000 cached COCO train2017 frames, 1,624 went to training, 358 to
the ID-based test and 18 to the existing audit. Structural and photo
template source IDs were excluded from both tests. Only canonical
non-person categories with at least eight training positives count.
Positives need aggregate annotated area of at least 2.5% per category.
The [protocol](PROTOCOL.md) and [scores](../run/vocab_evidence/evaluation.json)
give split details, labels, counts and all held-out rankings through fifth.

A hit requires any retained label among the first k suggestions. Of the 358
test frames, 306 had at least one such label. The other 52 were unscorable.
A matching secondary object can count, so this measures tag retrieval.

| Method | Hits at 1 / 306 | Hits at 5 / 306 |
| --- | ---: | ---: |
| Uniform random, expected | 8.91 | 42.93 |
| Training prevalence | 22 | 84 |
| Pooled statistics | 52 | 127 |
| RootSIFT residuals | 27 | 93 |
| Combined | 55 (18.0%) | 128 (41.8%) |

Of 56 categories present in the test labels, 28 were recovered at least once
in first place and 45 in the first five. The small gain over pooled statistics
alone is inconclusive. The separate 18-frame audit had 7 first-place matches
and 12 top-five matches. Restricting to the audit's six choices yielded 12
first-place matches, below the existing classifier's 14.

Manual review covered 24 regularly spaced eligible test frames and all 18
audit frames. The model placed all three audit airplanes first, but missed
all three giraffes even at five. Kitchen context helped surface oven and
refrigerator (77588). Oranges were labeled apple (81323), and a dog on a
bench drew sheep and bear (35438). This level of reliability is too low for
automatically assigning the first subject.

## Reproduction

From `latent_programs`, inference needs NumPy and OpenCV with SIFT.
The fit used NumPy 2.3.5 and OpenCV 5.1.0. Different OpenCV builds may
give slightly different descriptors. Fitting also needs `orjson`,
the local `cache/knowledge/annotations.zip`, the existing 2,000
`cache/inverse_frames/*-frame.rgb.png` files and the compiled catalog.
No downloads are performed.

```sh
export OPENBLAS_NUM_THREADS=1
python3 -m vocab_evidence.source
python3 -m vocab_evidence.features
python3 -m vocab_evidence.train
python3 -m unittest -v vocab_evidence.test_rank
```

The tests check rank format, vocabulary membership, split exclusions and
stored hit counts. With the local files they also replay 46 images
through the exported model.
