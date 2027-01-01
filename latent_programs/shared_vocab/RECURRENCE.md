# Can the encoder use recurring parts to find more objects?

This is a historical snapshot. The [next pass](MULTIPLE.md) removes the single-cat limit and examines human heads in groups.

The [second inventory pass](../run/shared_vocab/recurrence.json) found 25 additional object boxes and 21 additional visible masks. No earlier matched reference was lost. Of the original 35 development photos, 13 still have no named visible piece. The sharpest difference is between finding a face and estimating how far the body extends.

## How to read the counts

Use the selected rules in each audit. The [first pass](COVERAGE.md) explains the data, projection, one-to-one assignment and crowd policy. The input is the full image at a longest side of 160 pixels. Score boxes and visible masks independently at intersection over union of at least 0.50. A name can describe a background region or a part and can be wrong. Only COCO object categories enter the box and mask counts.

| Measure | First pass | Second pass |
| --- | ---: | ---: |
| Photos with no names, out of 4,932 | 3,433 | 3,389 |
| Photos with a COCO object proposal | 637 | 673 |
| Photos with at least one matching box | 310 | 335 |
| Photos with every non-crowd box matched | 26 | 31 |
| Object proposals | 743 | 783 |
| Matched boxes, out of 33,078 | 341 | 366 |
| Matched visible masks, out of 33,078 | 301 | 322 |
| Original 35 with no names | 18 | 13 |
| Original 35 with a matching box | 12 | 15 |
| Original 35 box matches, out of 240 | 14 | 17 |
| Original 35 mask matches, out of 240 | 10 | 13 |
| Additional review regions matched, out of 441 | 5 | 9 |

Of 783 proposals, 417 have no matching box. Rounding to the stored latent leaves 364 box matches and 322 mask matches. In a separate replay with supplied reference geometry, 31,222 masks match. Reference geometry, review notes and filenames are unavailable to the detectors. None of the 331 crowds are resolved. Eleven have some same-category overlap, all below half. Of the 441 [review regions](../run/shared_vocab/scene_notes35.json), 421 have no corresponding role, eight fail localization or assignment, and three fail the parent check. Background coverage outside the 35 is still largely unknown. No photo has been certified complete.

This is a development audit. Thresholds and failure modes were inspected across splits. The code uses no pretrained model or paid service. On 73 photos we repeated all three modes from scratch and verified the cached results. The shared JavaScript compiler checked 3,554 automatic and 33,850 reference bindings. The full image encoder, including catalog paths, also ran on the original 35 and six controls. It had the same 13 empty cases on the 35.

## Where each search helped

| Category | Non-crowd instances | Proposed bodies | Box matches | Mask matches |
| --- | ---: | ---: | ---: | ---: |
| Cat | 258 | 29 | 15 | 11 |
| Bowl | 666 | 4 | 4 | 4 |
| Toilet | 196 | 12 | 10 | 10 |

* The [bowl search](bowl_shape.py) checks a rim, vessel sides and a supported base. The front lip remains separately editable. A wider contour search admitted unrelated objects. In 3093 the bowl is localized but the banana crossing its rim is missing.
* The [raised seat check](raised_shape.py) verifies ring continuity and a hinge or pedestal on proposals from the existing fixture search. Seven more pass and six of those match on both measures. The rule alone accepts unrelated regions. It recovered 52068 under reflection, exposure shifts and mild blur.
* The [window search](window_shape.py) checks dividers and support from the outer frame. It produced 16 frames and 59 pane children. Visual inspection found 14 clear windows, one glazed door and one ambiguous hangar opening. Windows are outside the COCO category list. In 10008 and 64463 it finds the window and misses the beds.
* The [cat search](feline.py) emits at most one head per photo. On 82568 it finds the animal, ears and eyes in front of a slatted surface. The body mask scores 0.61. On 64423 the reviewed head scores 0.78 but the rear body and tail extend well outside the inferred body. In 95050 a corgi passes the head and body checks.

## Face location, parts and body extent

We marked [25 examples](../run/shared_vocab/cat_landmarks.json) by hand from RGB, none from the original 35. Each records the two ear tips, eye centers and nose. The [fitting script](measure_feline.py) uses the ears and eyes for alignment. Two directional tables use regularized covariance solves against increasingly difficult background patches from 589 development images. Some patches could contain unmarked cats. The tables contain 5,184 signed integers in units of 1/4096. Rebuilding them locally reproduced the stored file byte for byte.

Search over ten scales, then refine the strongest candidate over small changes of position, size and angle. Require opposite gradient signs on the two flanks of each ear. Normal and mirrored scans each accepted 28 photos with 26 in common. Keep the stronger result. The [part fitter](feline_parts.py) follows cheek and chin edges and checks both eye sockets. The [body estimator](animal_body.py) needs agreement across at least two scales around a head. Unrelated anchors frequently produce spurious bodies. One accepted face has no attached body.

An agent independently marked [58 anonymized photographs](../run/shared_vocab/cat_review.json) without seeing predictions. The sample includes every accepted head plus selected controls. Of 40 reviewed heads, 29 matched and 11 were missed. The review cannot estimate recall over the inventory.

| Selected sample | Matching heads / predicted | Ear tips within 10% of width | Eye centers within 10% of width |
| --- | ---: | ---: | ---: |
| All 58 photos | 29 / 30 | 47 / 57 | 48 / 56 |
| Outside the 25 positive examples | 17 / 18 | 28 / 34 | 27 / 34 |

Landmark distances use the reviewed head width on matched heads with visible points. Outside the 25 examples, the same 18 proposals yielded eight whole-cat box matches and six whole-cat mask matches. This gap survives correct face localization.

[Failure replay](probe_feline.py) compares both automatic scans with a search initialized at the reviewed center and size. It runs later checks even after an earlier rejection. The corrected seed has no automatic score and never enters the latent. In 11398 both scans favor a region to the lower right and fail the first check. After supplying the center, the two ears still have insufficient combined support. In 29643 the original peaks use widths of 24 and 29 pixels. Initializing at the reviewed large face yields strong flanks on both sides. In 66253 the 13 by 14 pixel head implies a search width near 17, below the minimum 24. On 94651 the one-head limit omits another animal.

## Try an edit

With the automatic archive available, move the head of 82568. Both ears and both eyes follow it. The body and the background slats stay fixed. The [edit test](test_feline.py) checks the expanded transforms.

```python
import json
from zipfile import ZipFile
from shared_vocab.library import Library

lib = Library()
with ZipFile("automatic.zip") as archive:
    z = json.loads(archive.read("82568/latent.json"))
moved = lib.edit(z, "cat head", move=[8, 4])
print(lib.describe(moved)["entities"])
```

## Reproduce locally

From the full research checkout in latent_programs, rebuild the tables if desired. The local image caches are required.

```sh
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1
python3 -B -m shared_vocab.measure_feline cache/rebuilt_votes.json
cmp cache/rebuilt_votes.json run/shared_vocab/cat_votes.json
```

Run the [inventory commands](COVERAGE.md#reproduce-the-audit) in a new output directory, preserving the earlier results. Then run the following. The comparison requires the previous audit directory and compares the selected after mode of each scorecard. The before mode in each run remains the older structural baseline.

```sh
python3 -B -m shared_vocab.audit_feline "$out"
python3 -B -m shared_vocab.probe_feline "$out"
python3 -B -m shared_vocab.compare_audits "$previous" "$out" "$out/comparison.json"
python3 -B -m unittest discover -s shared_vocab -t .
```
