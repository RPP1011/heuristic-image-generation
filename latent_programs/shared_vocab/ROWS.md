# Outdoor support, books and umbrellas

[Measurements](../run/shared_vocab/rows.json) · [Previous run](MARCH.md) · [Protocol](COVERAGE.md)

## Results on the 4,932 local photos

There are 2,168 photos with no visible automatic name, down from 2,565. Six of the 397 newly named photos have a correct individual detection. Most of the change comes from inferred outdoor surfaces. The remaining blank photos contain 12,204 annotated objects.

A detection must agree on class and reach at least 0.50 intersection over union. The joint score requires the same prediction to win the same reference in the separate one-to-one box and visible-mask assignments. Each percentage uses 33,078 non-crowd objects for recall and 2,277 individual predictions for precision. Only automatic structural predictions count. These are development numbers on repeatedly inspected photos.

| Test | Earlier matches | Now | Recall | Precision | After integer replay |
| --- | ---: | ---: | ---: | ---: | ---: |
| Box | 1,438 | 1,450 | 4.38% | 63.68% | 1,441 |
| Visible mask | 1,293 | 1,307 | 3.95% | 57.40% | 1,302 |
| Both | 1,200 | 1,212 | 3.66% | 53.23% | 1,206 |

Every earlier joint match survived. Integer replay drops 16 and gains 10. There are 917 photos with any joint match and 74 with all annotated individuals matched and no extra individual prediction. Even these photos may have unrecognized parts or missing backgrounds. Three proposals for 331 crowd groups give one passing box and no passing mask. The 24-photo omissions audit stays at seven of 239 regions.

The original 35 photos still have 38 joint matches out of 240 individual objects. Separate review of 441 structural regions improves from 39 to 42. Ground overlaps the reviewed surface by 88% in 6033 and 96% in 63958. The road reaches 96% in 67178. All three still pass after rounding. There are 365 missing roles, 21 unmatched outlines and 13 parent mismatches.

## Measuring an outdoor surface

The fitting set has 1,200 visually judged photos in the development and reserved splits, excluding the original 35. Each mark describes the estimated height of an outdoor ground or road surface reaching the bottom behind nearer objects. A digit gives the top boundary in tenths of image height. Indoor floor marks and negatives count against the outdoor test. No filename, COCO category, reference silhouette or review mark is read at inference.

The encoder measures orientations, recurring edge directions and changes in edge density on a 12 by 10 grid in the 160-pixel grayscale image. It pools these measurements over bands, compares left and right reflections, and uses separate weighted tests for an open surface, a road and the location of the horizon. A 50,818-byte JSON table holds the three linear fits and threshold votes. The grid is temporary. The scene stores one editable ten-point polygon behind the other pieces. Eight points trace a continuous boundary by following horizontal edges and the termination of upright structures. The other two close the polygon along the bottom.

An opening requires an outdoor score of at least 1.9 and mean bottom-band evidence of at least 1. A road vote of 4 can stand alone. With a previously detected traffic object a vote of 1 suffices. Other accepted regions use the broader ground label. A detected floor or water surface blocks a competing outdoor surface. The full inventory acquired 891 ground pieces and 19 roads.

| Separate checks | Photos | Marked outdoor | Proposed | Right presence | Half overlap | Half overlap and right role |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Fitting photos | 1,200 | 310 | 153 | 144 | 135 | 118 |
| Random diagnostic | 300 | 130 | 67 | 60 | 55 | 51 |
| Selected candidates | 216 | 191 | 174 | 161 | 145 | 131 |

The random diagnostic was drawn from the later shards. Three agents separately inspected 72 unmarked photographs each from a preliminary candidate pool outside the first two sets. All marks precede the final scoring. These are coarse estimates of support behind foreground objects, with uncertainty at sloping edges and occlusions. The diagnostic results informed rule selection. The selected set enriches likely positives and cannot estimate overall recall. Neither check establishes performance on unseen data.

## What failed

* The first fit yielded 906 raw candidates. After a slight blur there were 24 candidates and only 23 matched original outlines at half overlap. Repeating the outdoor fit with both the original measurements and 3 by 3 Gaussian blur at sigma 0.65, and lowering the admission threshold from 2 to 1.9, gave 929 candidates. Of these, 508 survived blur, 886 survived a 10% intensity increase and 929 survived reflection. The boundary and road tests still use the original images only. These are repeatability checks before resolving competing surfaces.
* Resized random noise produced a false ground. Almost constant edge energy across the grid gave no support for a boundary. The encoder now rejects grids whose edge-energy standard deviation falls below 15% of the stabilized mean. Replaying all 4,932 original searches gave identical outputs. The lowest ratio on an accepted original was 0.188.
* Water without a recognized wave pattern remains a common error, for example beneath the boat in 89582. Applying the existing wave votes as a veto removed many correct fields. A second classifier trained against the project's earlier water marks had the same issue. Neither veto ships. The indoor floor test also confused furniture and floors.
* Adding people from a reflected input alone yielded only 13 additional joint matches for 45 additional predictions. The experiment stays disabled.

## Individual objects and edits

The new shelf rule tests neighboring rows of upright strips with independent spine edges and common support. Fifteen predictions yield seven joint matches across 30455, 71265, 89405 and 99539. Three proposals survive blur. A radial umbrella check measures spokes or facets around a hub. A separate upright check measures a pole. All four new umbrella predictions match, including a studio umbrella in 99952. Its shaft follows the parent when moved.

Three ridges spreading from a common stem produce individual fruit outlines. Nine banana predictions across three images give one joint match in 92765. In 82438 and 87235 the visible fruit and annotated groups differ in granularity. Those proposals receive no joint credit. Tiny bunches in 51643 and 95744 remain unresolved.

Five tests edit a book in 71265, the umbrella in 99952, a banana in 92765, the road in 67178 and the ground in 63958. A transformation check verifies every affected part and every stationary sibling. The rendered scenes show the geometry available for editing. Most scene content is still absent.

The structural pass and full observer agree exactly in 12 of 18 examples. In 75002 the observer selects the umbrella catalog instance while the structural audit finds an umbrella outline. The observer adds branch and plant roles in 89405 and a canopy in 100827. It omits a wall in 97492. Two more photographs differ without changes to role sets.

## Reproduction

Use the local photo cache for fitting. The runtime includes the fitted tables. The scoring and terrain commands below take the extracted evidence directory, which must also contain the separately distributed automatic.zip for the terrain audit.

```sh
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1
python3 -B -m shared_vocab.measure_terrain /tmp/terrain.json
cmp /tmp/terrain.json run/shared_vocab/terrain_votes.json
python3 -B -m unittest shared_vocab.test_terrain_shape shared_vocab.test_stack_shape shared_vocab.test_parasol_shape shared_vocab.test_bunch_shape
python3 -B -m shared_vocab.accuracy /path/to/evidence
python3 -B -m shared_vocab.audit_terrain /path/to/evidence
```

The new detectors ran on every frame and all three controls. The evaluation reused unchanged earlier foreground measurements, recomputed the 12 frames with new individual candidates and inserted independently measured surfaces after foreground processing. A fresh 141-photo check included the original 35, all new individual candidates, the first 26 in the previous low-coverage queue, and random frames with and without surface proposals. Saved and fresh latents agreed in the baseline, accepted and experimental modes.
