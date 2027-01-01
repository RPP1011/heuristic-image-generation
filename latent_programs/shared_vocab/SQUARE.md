# People in groups, striped umbrellas, bottles and room surfaces

[Audit record](../run/shared_vocab/square.json) · [Earlier results](PLAZA.md) · [Scoring protocol](COVERAGE.md)

## Moving one bottle

The encoder writes an outline for the neck and binds it to the body with the same parent index that the editor and decoder use. In this hand-written example the left neck should follow its bottle 24 units right and eight down. The other bottle should stay fixed. Remove the parent index and repeat the same operation to leave the neck behind.

```python
from shared_vocab.library import Library

lib = Library()
z = {
    "vocabulary": lib.version,
    "instances": [],
    "structure": {"pieces": [
        {"role": "bottle", "form": "hide",
         "outline": [52,64,52,92,40,108,40,192,88,192,88,108,76,92,76,64]},
        {"role": "bottle_neck", "form": "bark", "parent": 0,
         "outline": [52,64,52,92,76,92,76,64]},
        {"role": "bottle", "form": "hide",
         "outline": [164,64,164,92,152,108,152,192,200,192,200,108,188,92,188,64]}
    ]}
}
before = lib.expand(z)
after = lib.expand(lib.edit(z, "left bottle", move=[24, 8]))
```

The test measures all three transforms with and without the attachment. A piece outline has integer coordinates. A shift uses multiples of four, even for an outline with finer coordinates. Six more edits use automatic latents. In 11291 the left bottle carries its neck while the second bottle and glass stay fixed. In 93620 only one of four people and its head move. The other controls move a person, two separate umbrellas and a window behind a monitor. These tests verify the binding and geometry. The decoder still draws coarse, plain shapes, including a plain umbrella despite using panel evidence for detection.

## What changed in the audit

The full audit counts 33,078 individual objects in 4,932 local COCO photographs. For each category the box and visible mask assignments separately maximize the number of matches at overlap IoU ≥ 0.50, breaking ties by overlap. A joint match requires both assignments to pair the **same prediction with the same individual**. The visible mask accounts for occlusion by later layers. Crowd groups, review regions, manual edits and experimental candidates receive no individual credit.

| Measure | Previous | Current | Recall | Precision |
| --- | ---: | ---: | ---: | ---: |
| Box | 2,059 | 2,099 | 6.35% | 65.02% |
| Visible mask | 1,891 | 1,927 | 5.83% | 59.70% |
| Joint | 1,764 | 1,799 | 5.44% | 55.73% |
| Joint after JSON replay | 1,751 | 1,785 | 5.40% | 55.30% |

There were 63 new predictions, 35 new joint matches and 28 additional unmatched predictions. No previous joint match was lost. Of the 3,228 predictions, 1,429 remain unmatched. Joint F1 is 9.91%. Macro recall across all 80 categories is 3.72%. At least one individual matched in 1,244 photos. Only 96 matched every annotated individual without extra scored predictions. The audit still found no visible name of any kind in 1,664 photos. Even an image with complete COCO matches can have missing objects, parts or surfaces.

| Partition | Photos | Targets | Earlier hits | Current hits | Added predictions |
| --- | ---: | ---: | ---: | ---: | ---: |
| Original | 35 | 240 | 43 | 44 | 1 |
| Lowest coverage | 35 | 771 | 0 | 2 | 2 |
| Remaining development | 3,200 | 21,002 | 1,163 | 1,187 | 40 |
| Previously reserved | 1,662 | 11,065 | 558 | 566 | 20 |

The priority set replaced two improved cases, 21175 and 90882, with 91636 and 92319. The previous partition record remains available. We examined reserved errors during development and earlier fitting included images from that partition. These numbers describe this dataset. They cannot establish accuracy on new photos.

Of 31,279 missed individuals, 6,880 belong to 35 categories with no predictions anywhere. Another 19,557 had no same-category prediction in their photo. A further 3,786 exceeded the number of matching class predictions there. The remaining 1,056 failed placement or assignment. With those predicted counts even perfect placement could match only 2,855 objects. Geometry alone cannot close the gap.

Separately, earlier review classified 209 of the 331 crowd regions as clear, 108 as uncertain and 14 as mismatches. Automatic same-category masks now overlap 87 groups and cover at least half of five. Overlap increased for 15 groups. Individual overlaps cannot certify that the system understands a group. Of 441 supplemental review regions the encoder matched 67 outlines and 61 visible areas with correct parents, up from 64 and 58. After integer replay those counts are 65 and 60. Omissions outside those regions remain open.

## Which earlier decisions discarded real people?

The [existing upright search](stroll_shape.py) measures local gradients, using a small template fitted in this project. It keeps up to six detailed windows. The [new grouping test](peer_shape.py) reuses those measurements. Only earlier accepted figures with an attached head establish scale. The search compares height and top position before and after contour fitting and tests whether the lower edges have more contrast than the interior. With no earlier figures it requires several distinct aligned windows and checks for gaps. At a row end it requires stronger stance evidence. It rejects projected figures more than one quarter hidden by existing foreground shapes. A new figure never supports a second one in this pass.

* In 1,168 independently inserted development candidates, ranking the top 50 by detector score gave ten joint hits. Subtracting four times the discrepancy from nearby people gave 19. Uniformly shrinking or widening the fitted contour by 10% reduced the number of isolated shapes meeting both overlap thresholds from 146 to 141 or 140. Those isolated comparisons ignore assignment and later occlusion.
* The first grouping test yielded 31 matches from 70 additions. Distinct spacing alone gave 30 from 66. The final test gives 30 from 57, including 25 of 47 beside prior people and five of ten with only aligned windows. It loses one valid early proposal while eliminating twelve unmatched ones. In 17376 a person now passes without filling the surrounding crowd. In 94700 the earlier context test discarded a well-localized pedestrian. The new test recovers that person. A zebra, a vase and part of a truck still suggest people in 75479, 99311 and 101140.
* We used the [weight inspection tool](stroll_probe.py) to reproduce all 57 new upright scores from their 1,080 cell contributions and bias within 0.00002. Of the 30 joint hits, nine failed the earlier score threshold and 21 failed its context check. Among the 27 unmatched predictions the corresponding counts were eight and 19. Mean raw template response was 0.569 versus 0.504. The zebra had a higher response than the person in 17376. Removing the upper or middle row contributions independently prevented all 57 selections at fixed candidate locations. Removing the lower rows eliminated all 30 hits and 26 of 27 unmatched predictions. The rows identify positions in a window. They do not prove recognition of anatomical parts.
* A separate test on the 70 focus images compared six ways to allocate 420 total detailed windows. With all filters disabled, score ordering gained seven fitted people from 394 insertions. A 3 by 2 grid gained nine from 404. One improved because a spurious silhouette occluded excess area. In 49866 the grid genuinely recovered a standing passenger at rank eight after suppression, with box IoU 0.793 and visible mask IoU 0.552. The score and height checks both rejected it. None of the six alternatives produced an accepted match through the old context check. We retained the original ranking.

The full audit matches 1,080 of 9,181 people and 719 of 23,897 other individuals. Among 1,466 photos with several people, 938 have zero correct people, 309 have one and 219 have several. Just 48 match all people. An attached head does not establish facial identification.

## Other structures and failure cases

* [Alternating canopies](clustered_shape.py) gained two joint matches, bringing umbrellas to 18 of 416. A displaced hub and unequal projected axes allow foreshortening. The detector checks the angular pattern at several radii and follows each panel to its edge. Lettering on a brightened stop sign in 98639 produced a strong fourth harmonic. Requiring every bright sector to exceed both dark neighbors rejected the sign. Both new umbrellas survive reflection and 10% gain but disappear under mild blur. One of nine umbrellas matches in 93070.
* [Bottles](flask_shape.py) gained three matches from four new predictions, reaching 23 of 1,027. The search requires a closed neck, paired shoulder expansions and a sustained dark body or a visible heel. A brightened elephant foot in 97610 mimicked a heel. Requiring both sides to stay distinct above a visible base rejected it. The cow leg in 90056 still passes. A dark bottle on a dark counter can lose one side, so this additional check applies only where a heel was measured. There are too few examples to infer broad reliability.
* [Room surfaces](backing_shape.py) use existing room evidence, persistent vertical edges, exposed surface area and a change in texture below. Bright openings need opposing jambs. In 3823 a window and a wall behind a monitor now match review regions. In 64463 the exposed wall beside the curtain matches. All three gains survive rounding and visibility checks. In 5038 the wall also covers part of an undetected head. The new surfaces sit behind existing families, preserving their parent indices.

## What failed under reflection?

With the previous geometry fixed, we repeated just the new tests on 224 photos. This included the original 35, the next 35, every changed photo and 96 randomly selected others. Horizontal reflection preserved 14 of the 35 new matches and gained four different ones. Raising intensity by 10% preserved 29, adding two others. Mild blur preserved 19, adding two others. None of the 96 additional photos changed. Selection was conditional on the original results, so these are sensitivity checks.

To separate the stages, we repeated the person search in the 51 affected photos, always transforming the earlier context consistently. Reflection alone preserved nine of 30 new matches. Mirroring only the original peak coordinates and retaining their original scores, then measuring features and fitting contours from the flipped image, preserved 29. Transporting all detailed window measurements also preserved 29. Transporting the fitted contours as well preserved all 30. This points to the peak search and its scoring as the dominant source of the orientation difference. The replay used no reference geometry.

We also ran both directions on the full 4,932 images using three CPU workers in 213 seconds. We mirrored the peaks back before extracting features and fitting contours on the original photo. Replacing the single pass with the reversed search recovered nine different people and lost 20 earlier gains. Pooling both sets before choosing the six windows gained seven and lost six. Running both separately and combining their detections gained nine more matches from 29 extra predictions. None improved either focus set. The combined search produced errors on a building window in 92648 and a baseball player's lower legs in 91643. We kept the one-direction search. The other variants are recorded separately in the evidence bundle.

## Verification and limits

The new predictions include three without even a non-crowd target of that class in the photo. Among the remaining unmatched predictions, 16 have poor overlap with every target of that class, three have at least 0.25 overlap for both metrics without passing either threshold, five pass the box threshold alone and one passes the mask threshold alone. For this diagnostic only, we maximized the smaller of the two overlaps. The primary one-to-one evaluation is unchanged. In 96640 one person drops from mask IoU 0.51220 to 0.48276 after integer rounding despite an unchanged 0.55751 box IoU. Across all categories rounding loses 27 matches and gains 13 different ones.

The [integration](scene_checks.py) measures the upright search once per input. It consumes the same earlier predictions in the live path and in the structural study. Inference uses pixels and prior automatic geometry. Photo identifiers and COCO annotations serve retrieval and evaluation only. No frozen outside model, annotation-derived prediction, paid service or new learned weights entered this change. The filters and thresholds are programmed. They reuse locally fitted gradients and existing editable roles.

All 4,932 structural records were scored, reprojected, and compiled. The audit reused prior measurements, ran the new passes over the whole archive and verified fresh full inference in all three modes on 129 photos, including every change, both focus sets and 44138. The separate live observer reproduced the same scored integer identities in all 13 selected examples. Nine latents agreed exactly. The live path added a wall in 93070 and a canopy in 93620 and 94700. In 95161 it changed geometry while preserving the set of roles. These differences are open issues. Live observer parity on the entire dataset has not been established.

The CPU scans for exposed surfaces, radial umbrellas and bottles took approximately 3, 21 and 28 seconds with three, three and two workers respectively under varying load. A combined scoring and fresh verification run took 256 seconds. The evidence bundle includes per-image results, rule traces, the comparisons before and after each filter, 80 category denominators, and the reference-only controls. The separate runtime includes the vocabulary and decoder. The study requires the original local COCO cache for fresh input measurements.
