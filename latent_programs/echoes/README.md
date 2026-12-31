# Predicting the missing tile from the visible scene

The 39,972 [precommitted queries](PROTOCOL.md) were sealed in commit
1033534 before scoring. The [test](test_ring.py) changes every hidden
pixel and checks that neither the matching locations, transformations,
weights nor any output depend on the answer. The tests use photographs
from previously studied development cohorts. All intervals below use
paired resampling of photographs.

| Cohort and method | RGB5 mean squared error | Motif | Quadrant | Both |
|---|---:|---:|---:|---:|
| COCO · immediate boundary | 11.64 | 20.15% | 46.51% | 11.81% |
| COCO · ordered | 10.57 | 22.45% | 45.89% | 13.36% |
| Open Images · immediate boundary | 11.49 | 20.29% | 46.52% | 12.13% |
| Open Images · ordered | 10.21 | 22.21% | 46.40% | 13.75% |

Ordered residuals reduced error and helped identify the signed motif.
Position accuracy against the immediate boundary declined by 0.62 points
on COCO (95% interval −1.06 to −0.17) and 0.12 on Open Images (−1.35 to
1.15). The joint success requirement failed. The count includes 12
questions on each of 2,931 COCO and 400 Open Images photos. No claims of
semantic part recovery follow from these local patterns. See the
[complete scores](../run/echoes/scores.json) for the high-variation,
rotated residual and translation-only controls.

Run `python3 -m echoes.forecast`, then `python3 -m echoes.score` with the
original caches from [discovery](../discovery/README.md). Forecast values
are signed integers in units of 1/256 RGB5. Superseding instruction
during this study prohibited compositing in or after the decoder.
The planned tests of old layered rendering and material weights were
therefore set aside. [The new scene study](../confluence/README.md)
replaces that part of the work.
