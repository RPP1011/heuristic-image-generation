# Measuring a person from a local head and shoulders

[Audit results](../run/shared_vocab/gait.json) · [Scoring protocol](COVERAGE.md) · [Previous checkpoint](SPANS.md)

The new search added 89 people in 78 photographs. **35 passed both object tests, 54 failed.** Two visual reviewers agreed that 78 of the 89 proposed head centers were on people. The largest remaining problem on this sample is the outline below a correctly located head.

## What passed

All measurements use the automatic structural path. The class must agree. A box and visible mask each need at least 0.50 intersection over union with the same non-crowd instance under separate one-to-one assignments. A second pass scores the saved integer JSON. No review is a prediction.

| Metric | Earlier hits | Current hits | Recall | Precision | Integer JSON hits |
| --- | ---: | ---: | ---: | ---: | ---: |
| Box | 1,683 | 1,728 | 5.22% | 64.19% | 1,718 |
| Visible mask | 1,523 | 1,566 | 4.73% | 58.17% | 1,558 |
| Both | 1,418 | 1,453 | 4.39% | 53.97% | 1,444 |

* The collection contains 4,932 photos and 33,078 non-crowd objects. There were 2,692 predictions. Precision fell from 54.48%. There are 31,625 misses and 1,239 unmatched predictions. Of 9,181 people, 925 matched both tests.
* 1,095 photos have at least one joint match. Only 89 photos have every annotated individual matched with no extra prediction. That test leaves the background, unannotated objects and structural parts unresolved. 1,762 photos have no visible name.
* The original 35 stay at 42 of 240. The 26 lowest-coverage photos in the previous queue went from zero to one of 741. The person at the right edge of COCO 98233 has box overlap 0.9455 and mask overlap 0.8903. Thirteen people are annotated in that image. One was found.
* The 441 supplemental regions still have 44 matches. Of 331 crowd groups, 74 overlap at all and only two have at least half their area covered. This is a coverage probe. None is certified complete by overlap alone.

## How the search works

[The detector](gait_shape.py) works on the unpadded image at up to 448 pixels on its long side. It searches a gradient field at eleven head diameters. For each of up to fourteen local peaks, it compares the crown, jaw and shoulders, the opposing sides below them, changes in width and continuation of the same edges above and below. The head verification score is a sum of threshold votes. It is not a probability.

A strong peak can stand alone. A weaker one can have support from a separate peak of similar size at a similar height. For a figure cut off by the lower edge, a crown and a continuous side widening below the head can substitute for missing foot evidence. Previously claimed heads are skipped. Each new person and head consume two linked pieces. Existing foreground subjects can hide them. The detector never reads a photo identifier, a review file or a reference mask.

The search can only address a fraction of the misses. In the 26 priority photos the initial fourteen peaks per photo gave only eleven matching person boxes out of 212 people with a standard body under each head. Increasing the quality of the body fit cannot fix the missing peaks.

## What transfers

Three reviewers used separate batches of 1,000 candidate-centered RGB views from a pool of 1,620 photos. They identified 676 human heads, set aside 176 ambiguous candidates and supplied approximate bottom, width and horizontal offset in units of the candidate diameter. Left and right shifts have opposite signs. The [training records](../run/shared_vocab/gait_marks.json) contain three dictionaries keyed by photo for offline remeasurement. A row holds x, y, diameter and either those three estimates, null for a negative or a question mark for an excluded example.

In three folds split by batch, a score of at least 1.5 selected 214 reviewed peaks. 203 had a human mark. This diagnostic precedes duplicate removal and the additional support checks. Many of the easy positives already had a label. Average absolute error on marked positives fell from 1.91 to 1.35 diameters for the bottom, from 0.50 to 0.38 for torso width and from 0.29 to 0.28 for lateral shift.

| Photos | New predictions | First joint matches | Final joint matches |
| --- | ---: | ---: | ---: |
| Fitting pool of 1,620 | 60 | 19 | 27 |
| Separate 1,295 native frames | 27 | 5 | 7 |
| Previous priority 26 | 1 | 1 | 1 |
| Original 35 | 0 | 0 | 0 |
| Other 1,956 small frames | 1 | 0 | 0 |

The separate pool was reserved for the first evaluation of this addition. The width decision followed that evaluation. The final figures are development results. These photos have also been used by earlier studies. The first score is the more informative transfer estimate for this experiment.

## Which part failed

Holding the same 89 head proposals, layer order and prior predictions fixed, we replayed combinations of three measurements. The baseline uses a bottom 6.35 diameters below the center, width 2.32 diameters, zero lateral shift and the same tapered outline.

| Measured quantities substituted | Box | Mask | Both |
| --- | ---: | ---: | ---: |
| None | 36 | 31 | 28 |
| Shift | 36 | 32 | 28 |
| Width | 32 | 27 | 21 |
| Width and shift | 33 | 31 | 23 |
| Height | 45 | 41 | 35 |
| Height and shift, selected | 45 | 43 | 35 |
| Height and width | 34 | 36 | 24 |
| All three, first evaluation | 35 | 39 | 25 |
| Independent manual estimates on 84 figures, diagnostic only | 45 | 48 | 38 |

Manual torso width and the silhouette including arms are different targets. The narrower torso estimates hurt whole-object localization. The runtime keeps the common width ratio and exports only head, height and shift checks. The last row changes the measurements for 84 candidates and leaves five others as detected. It never contributes to the score. Even those corrections only produced three more joint matches than the selected rule.

Of the 78 agreed human locations, 34 passed both object tests. Another 40 had centers inside individual person masks but failed one or both tests. The two reviewers also agreed on five nonhuman locations, four depictions and one unclear case. They disagreed on one other location. A person on a display accounts for the 35th COCO match. In a pool scene the new rule incorrectly called a duck a person. At a desk it mistook part of a monitor for a person. A plausible center can also hide a large error in a sitting, bending or partly occluded body.

## Reproduction

The [offline fit](measure_gait.py) needs the local photograph cache and scikit-learn. It reads only the candidate reviews and their RGB sources. The runtime uses [exported threshold checks](../run/shared_vocab/gait_votes.json). From the latent_programs directory, run the following commands with a new output path.

```sh
OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 python3 -B -m shared_vocab.measure_gait /tmp/candidate-votes.json --validate
cmp /tmp/candidate-votes.json run/shared_vocab/gait_votes.json
python3 -B -m unittest shared_vocab.test_gait_shape
```

The automatically encoded 98233 scene below can be edited with no source image. The body and head each move 48 grid units left. The geometry is coarse. The other people, sky and kites are absent.

```python
from shared_vocab.library import Library
lib = Library()
z = {"vocabulary": "20dab11d4985b375", "instances": [], "structure": {"pieces": [
    {"form": "fabric", "role": "person",
     "outline": [232,158,217,166,213,184,215,212,216,224,254,224,255,212,256,184,255,166,244,158]},
    {"form": "skin", "role": "person_head", "parent": 0,
     "outline": [229,149,232,142,238,141,245,142,248,149,247,157,243,162,234,162,230,156]}
]}}
before = lib.expand(z)
after = lib.expand(lib.edit(z, "person", move=[-48, 0]))
```
