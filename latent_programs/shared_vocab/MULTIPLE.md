# Which detections become editable pieces?

A rule proposes measured outlines. The image encoder can admit several independent families, deduplicate conflicting hypotheses, attach children and decide their drawing order. [Example code](frames.py) projects accepted shapes into integer scene coordinates under `structure.pieces`. The latent stores the role, material form, outline and optional parent index. The evidence record stores measurements and uncertainty. The renderer can run with the source photo and all detector code absent.

This is the structural image path. The [full observer](https://github.com/RPP1011/heuristic-image-generation/blob/f77fb3ef9cc8759a740e5a588133c213be18d5ca/latent_programs/shared_vocab/observe.py) also has catalog and appearance paths. In the default photographic workflow it tries the structural rules when it has no catalog instances. The audit deliberately isolates structural perception. Expression through the shared decoder is still schematic.

## Edit the actual output

Photo 94651 contains two cats. The earlier rule found only the right one, extended its body over both animals and mistook part of its face for a small person. The current result has two separate bodies and heads. Each head has two ear children. The right one also has two eye children. The left head is turned, so the frontal eye estimator abstains.

```python
import json
from zipfile import ZipFile
from shared_vocab.library import Library

lib = Library()
with ZipFile("automatic.zip") as z:
    scene = json.loads(z.read("94651/latent.json"))
moved = lib.edit(scene, "left cat", move=[-24, 12])
```

The edit adds a shift to the seventh piece, which has index 6. The other nine entries in the latent remain unchanged. In the expanded scene the left body, head and ears move together. All six transforms on the right stay fixed. A separate control moves a person in 67988 and leaves the other person fixed. The four window bands in 67178 move with their bus. The door and glazing in 65358 follow the oven.

There are three distinct uses of names.

* The visual detectors score local edges, contours and relative positions. No text, ID or externally supplied annotation identifies what is in the photograph.
* The [shared text planner](../../docs/generator/vocabulary.mjs) tokenizes the prompt with a regular expression and looks up the longest matching sequence of words in the alias dictionary. Separate rules inspect counts, modifiers and relations. In this build, “two cats” works and “two felines” has no known subject.
* The [editor](../../docs/generator/entities.mjs) looks up a normalized ID, display name or alias. “LEFT_cat” and “left cat” both select piece_7 here. “cat on the left” is unrecognized. “cat” is ambiguous. Selecting an entity does not run perception again.

## Where single detections came from

The previous cat search refined just one maximum per scan direction and selected one winner across both. [Local peak search](feline.py) now tests distinct locations at each scale, then merges overlapping responses across scales and directions. On this inventory the same 30 heads passed the original verification. Removing the limit by itself recovered none.

In 94651, the other cat gave initial scores 1.43 and 1.41 against a minimum of 1.49. Even bypassing that gate, the aligned scores near 2.95 fell short of 3.64 and the ear checks failed. [A second search](companion_shape.py) requires a nearby, independently detected head. It matches weaker peaks across both directions, keeps the ears fixed, allows the lower face to shift two cells horizontally and checks for a separate upright torso. A weak detection cannot start another search. If a broad body spans the two centers, the first animal's body is refitted with upright support. An inferred human head less than half the width of a cat head and centered inside it is suppressed. These are heuristic choices. The conditional search has only one positive example, also used during development. Mild blur still defeats it.

In the [58-photo review](../run/shared_vocab/cat_review.json), 30 of 31 predicted heads match 40 marked heads. The dog in 95050 remains a false positive. In 94651 the head boxes score 0.85 and 0.73. The two bodies have overlaps of 0.57 and 0.57 with separate polygons in one COCO annotation. The union improves from 0.25 to 0.58. The earlier oversized box passed against the joint extent. The two new boxes each fail against that same joint extent. Keep the official loss and the component diagnostic separate. Neither polygon earns extra detection credit.

## Human heads in groups

We manually estimated [219 head centers and widths](../run/shared_vocab/shoulder_marks.json) in 137 development photos, with another 346 backgrounds. Empty lists may contain overlooked people. The new fit excludes the 35 original review photos. Some of those photos informed earlier detectors.

1. [Measure](measure_profiles.py) shared weights on a 13 by 13 grid. Each cell has six unsigned directions and two signed components. Use a regularized covariance solve and repeat four times with candidate patches, including high scoring background regions. Quantize the two tables in units of 1/4096.
2. [Learn](measure_relative.py) 160 threshold comparisons with discrete AdaBoost. Each compares two sites on one channel of a normalized 15 by 15 grid. Channels measure brightness, edge strength and local contrast. The signs, thresholds and weights are explicit. Both fitting programs reproduced the stored files locally. No gradient descent or pretrained model was used.
3. [Search](profile_shape.py) the same image at 14 head sizes. Refine each surviving peak with the two mirrored sets of comparisons. Small heads and lower scores also require shoulder and stance or truncation evidence. Reuse the existing torso and stance fits. When proposals overlap, place newly inferred torsos behind earlier foreground person outlines. This ordering removed three losses of earlier visible masks. It can still misjudge occlusion.
4. Suppress duplicate head hypotheses. The new search initially considered five peaks per image. Testing every separated peak above the cutoff added four proposals across 101575 and 94774, three box hits, two mask hits and two matched head centers. Other legacy searches retain their own budgets. The latent still has a 96-piece limit.

Two agents reviewed [180 anonymous RGB photos](../run/shared_vocab/profile_review.json) with coordinate rulers and no detections shown. They marked 424 human heads including profiles and backs. The images include all 168 photos with newly accepted human heads and 12 controls. This selection favors the new method. It cannot estimate population recall. A center matches at distance up to 35% of marked width with a predicted width between 60% and 150% of the estimate. Match one to one. Tiny heads and crowded scenes have uncertain marks.

| On these 180 photos | Previous | Current |
| --- | ---: | ---: |
| Proposed human heads | 41 | 227 |
| Matched centers | 28 | 185 |
| Photos with at least two matched centers | 3 | 29 |

The reviewers saw at least two people in 89 photos. Of the 186 newly proposed heads, 157 passed the center check. Outside the new fitting photos, 143 of 171 passed. The heads are outlines with no human facial landmarks. In 93893, toys elicit three false people. In 63648 the child is still missing.

## Full development audit

[Results](../run/shared_vocab/multiple.json) compare the selected [previous rules](RECURRENCE.md) with the selected current rules. Thresholds were inspected across splits. Treat all results as development data. No photo has been certified complete.

| Metric | Previous | Current |
| --- | ---: | ---: |
| No named visible piece among 4,932 photos | 3,389 | 3,269 |
| Photos with an object proposal | 673 | 824 |
| Photos with at least one matched box | 335 | 456 |
| Photos with all non-crowd boxes matched | 31 | 31 |
| Proposals in the 80 COCO categories | 783 | 993 |
| One-to-one box hits among 33,078 objects | 366 | 513 |
| One-to-one visible mask hits | 322 | 450 |
| No names among the original 35 photos | 13 | 9 |
| Box hits in the original 35, out of 240 | 17 | 21 |
| Mask hits in the original 35 | 13 | 17 |
| Matched supplemental regions out of 441 | 9 | 14 |

At IoU of at least 0.50, 148 new box hits and one lost hit give a net gain of 147. All 322 prior mask hits were preserved. After scene rounding, 512 boxes and 449 masks match. Of the measured proposals 480 have no box match. All 331 groups remain unresolved. In 96737 one large false person covers most of a small crowd mask but only 3.2% of that proposal lies inside the group. It earns no credit.

The [bus](vehicle_shape.py), [oven](oven_shape.py) and [remote](remote_shape.py) searches each worked on a narrow family. All 13 bus, eight oven and three remote proposals passed both measures across 186, 204 and 314 respective instances. Bus detection struggles with missing ground contact and side views. Blur loses five ovens and admits three unrelated objects. Most keypads lack a supported casing. The rule in 33753 represents a single unresolved keypad. In 28978 it measures four controls, three of which match the supplemental review. These rules use programmed geometry.

## Reproduce the measurements

Use the full research checkout, local caches and dependencies described in the [inventory protocol](COVERAGE.md#reproduce-the-audit). Keep the previous output directory. Run the following from latent_programs.

```sh
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1
python3 -B -m shared_vocab.measure_profiles cache/profile_votes.json
cmp cache/profile_votes.json run/shared_vocab/profile_votes.json
python3 -B -m shared_vocab.measure_relative cache/profile_checks.json
cmp cache/profile_checks.json run/shared_vocab/profile_checks.json
```

Repeat the inventory protocol with a fresh output folder. Run the additional comparisons below. The recorded audit reused per-rule passes. A complete replay on 99 photos in three modes produced identical latents. The full observer also ran on the original 35 and selected additional photos. The JS compiler verified 4,173 automatic and 33,850 reference bindings. All computation was local.

```sh
python3 -B -m shared_vocab.audit_feline "$out"
python3 -B -m shared_vocab.audit_profiles "$out"
python3 -B -m shared_vocab.compare_audits "$previous" "$out" "$out/comparison.json"
python3 -B -m unittest discover -s shared_vocab -t .
node --test --test-isolation=none ../tests/*.test.mjs vocab_posters/check.test.mjs
```
