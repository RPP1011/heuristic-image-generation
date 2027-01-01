# Cups, suspended signals and toys

[Full record](../run/shared_vocab/plaza.json) · [Previous measurements](COMMONS.md) · [Scoring protocol](COVERAGE.md)

## Move a mug and keep its handle attached

The following scene bypasses perception. It gives the first cup a separately editable handle. Move the left cup 24 units right and eight down. The handle should follow and the other cup should stay fixed. Removing just the parent field leaves the handle behind. The test compares every transform with and without the binding.

```python
from shared_vocab.library import Library

lib = Library()
z = {
    "vocabulary": lib.version,
    "instances": [],
    "structure": {"pieces": [
        {"role": "cup", "form": "clay", "outline": [32,80,76,80,70,132,38,132]},
        {"role": "cup_handle", "form": "clay", "parent": 0,
         "outline": [72,92,88,88,96,98,92,114,72,118,74,110,86,106,84,96,72,100]},
        {"role": "cup", "form": "clay", "outline": [158,80,202,80,196,132,164,132]}
    ]}
}
before = lib.expand(z)
after = lib.expand(lib.edit(z, "left cup", move=[24, 8]))
```

The six edits of inferred scenes cover two cups, two selected members of signal pairs, a toy head and a whole toy. Eyes and nose move with the head. Moving a body moves both levels of descendants. Other transforms stay fixed. The decoded images show coarse geometry. The tests establish control of the inferred instances, with no evidence yet for learning the binding from images alone.

## How much was detected?

On 4,932 local COCO images the structural audit made 3,165 individual predictions against 33,078 non-crowd instances. Box and mask assignments independently maximize the number of same-class matches at IoU ≥ 0.50, breaking ties by overlap. A joint match requires the same detection and individual in both assignments. The mask uses visible area after later layers claim their pixels. Omitted classes stay in the denominator. Manual scenes, reviewed regions, speculative candidates and group overlap receive no credit.

| Test | Previous hits | Current hits | Recall | Precision |
| --- | ---: | ---: | ---: | ---: |
| Box | 2,044 | 2,059 | 6.22% | 65.06% |
| Visible mask | 1,876 | 1,891 | 5.72% | 59.75% |
| Joint | 1,749 | 1,764 | 5.33% | 55.73% |
| Joint after integer JSON replay | 1,736 | 1,751 | 5.29% | 55.32% |

The joint F1 score was 9.73%. Macro recall averaged 3.71% over 80 classes. At least one individual matched in 1,237 photos. All annotated individuals matched without extra scored predictions in 96 photos. Even those photos can have missing parts or background labels. The audit found no visible name in 1,669 photos. The original 35 photos improved from 42 to 43 of 240. The next 35 lowest-coverage photos improved from zero to five of 786, in just two photos. Nine additional matches came from the remaining 3,200 development photos. No previous joint match was lost.

The 1,662 reserved images stayed at 558 of 11,065 (5.04% recall, 53.81% precision). We examined reserved errors before adding two rejection checks. Earlier body fitting also used 109 of these photos. These are development measurements. The 15 gains all came from nine development photos and do not establish transfer. We retained the previous reserved split, swapping two improved priority photos for the next two low-coverage development cases. Historical splits are preserved separately.

Of 31,314 misses, 6,880 belong to 35 classes with no predictions anywhere. Another 19,637 had no prediction of that class in the photo. A further 3,762 exceed the number offered there. The remaining 1,035 failed placement or assignment. Even perfect placement with these counts could match at most 2,799. There were 1,401 unmatched predictions. Among objects with shorter box sides below eight samples in the 160-pixel frame only 212 of 12,066 matched.

Separately, the 441 reviewed regions yielded 64 outline matches and 58 visible matches including parent checks, or 62 and 57 after rounding. Of 331 crowd regions, review marked 209 clear, 108 uncertain and 14 mismatched. Same-class predictions overlap 84 and cover at least half of four. This overlap cannot certify detection of a group. Omissions beyond these reviews remain open.

## Where the changes helped

* [Cups](tumbler_shape.py) gained six matches across three photos, bringing the total to 12 of 816. In 90882 the previous rim search missed a tilted row. One-sided handle loops, common spacing and a shelf edge recovered four of 13 cups. Parallel clear wall edges above a bounded liquid region and a curved base recovered two glasses elsewhere. A first pass also proposed 29 unmatched vessels, including grilles and a doughnut. Those errors motivated tests of asymmetry, ledge support and fill consistency. The handle rule assumes right-facing handles.
* [Signals](junction_shape.py) gained six across four photos, reaching 37 of 427. Small dark housings interrupt a thin support. A top attachment requires two aligned housings with a connecting cable. Existing lens searches fail when the signal is just a few samples wide. The search makes no lens or color claim. A wall in 88183 and a lattice in 88549 triggered the new rule. A [clearance check](proposal_checks.py) now tests the area beyond the arm.
* [Toy bears](softtoy_shape.py) gained three across two photos, reaching six of 247. The rule allows a displaced nose with two eyes and a supported head outline when the ears are hidden. A torso estimate follows the head angle. Accidental triangles on food and diners in 18467 and 89629 led to a check for two unclipped sides or a side and base. No bears matched among 13 at the tea party in 55467. In 47178 only one of nine matched. The false person overlapping a toy in 90520 remains.

Before the two final checks there were 19 new predictions. All four unmatched examples were reserved. On 70 focus images, 12 other images with proposals and 96 sampled reserved negatives, we varied only the new searches while holding prior geometry fixed. The 15 additional matches fell to 11 under reflection, 14 under a 10% intensity gain and four under mild blur. The 96 sampled negatives produced no new labels. These checks use selected images and cannot estimate general accuracy.

### Two errors after detection

In 21175 nearest rounding of a thin signal displaced seven pixels in the ownership mask. Box IoU fell from 0.558 to 0.477. [Cell-preserving rounding](quantize_outline.py) for thin, axis-aligned, pixel-aligned rectangles at sufficient grid resolution recovered the original mask and box score. It also preserved the masks of 18 existing details across 11 other photos. Overall integer replay still lost 26 joint matches and gained 13 relative to measured geometry.

In the live encoder on 93641 an anonymous quadrilateral covered most of the correctly measured glass. [Placement](proposal_checks.py) drops an anonymous panel when a cup explains over 75% of the larger area, both outlines are convex and the panel has no parent or children. Three fresh glass and mug encodings matched the audit exactly. Tests keep named, attached, partially overlapping and larger panels. The correction left the measured audit unchanged.

## What a locally fitted detector sees

We compared the earlier structural search with the existing [upright detector](stroll_shape.py) on the same photos. Both use parameters fitted within this project. The latter starts with a 15 by 9 grid of six unsigned gradient orientations and two signed components. The 1,080 weights and bias came from a previous fit using local body marks. The [probe](stroll_probe.py) reconstructs the padded image pyramid, multiplies each activation by its weight and checks the sum against the actual window score within 0.00002. The row bands describe grid positions. They cannot identify semantic parts on their own.

The earlier path matched 1,024 people. The upright search added 26 and lost none. Now 1,050 of 9,181 people and 714 of 23,897 other objects match. Among 1,466 photos with multiple people, 945 have no correct person, 307 have one and 214 have several. Only 47 match all people. A head piece is not evidence of successful face recognition.

To isolate a filter, we inserted the same fitted contours against the earlier scenes with progressively more checks. These figures concern people only. Each row starts from the same earlier scenes.

| Active checks | Additional predictions | Joint gains | Joint losses |
| --- | ---: | ---: | ---: |
| Combined local score ≥ 2.55 | 756 | 130 | 1 |
| Also limit height to 65% of frame | 654 | 118 | 1 |
| Also require compatible neighbors or play context | 41 | 26 | 0 |

In 19096 each path supplied two of four people. In 95808 the nearby-evidence check rejected a fifth person whose fitted box and mask reached 0.781 and 0.686. In 88507 two snowy trees supported one another. An earlier stage kept up to 60 local peaks per image. Approximate upright boxes around those peaks covered 2,818 people one-to-one, with no mask test. For 347 earlier correct detections, no retained peak had a proxy box reaching 0.50 IoU. In 101053 a suitable peak was below the top 60. In 101622 even the dense grid could not place the upright envelope on the cropped person. Improving rank could address the first failure. The second needs different geometry.

Across the 41 accepted windows, the upper three interior rows contributed 1.38 on average for matches and 1.40 for misses. Removing just that contribution at the fixed window failed selection for all 41. The lower four rows contributed 0.82 and 0.68. We tested this distinction on rejected candidates in other photos, excluding all 23 photos used for that comparison and 331 used for the body fit. We ranked 366 development and 167 reserved candidates and inserted each ranked set into the current scenes.

| First 50 by ranking | Development joint gains / losses | Reserved joint gains / losses |
| --- | ---: | ---: |
| Existing combined score | 8 / 0 | 7 / 1 |
| Score plus twice the lower contribution | 12 / 0 | 6 / 1 |
| Reflected response | 5 / 0 | 9 / 1 |

The reflected ranking inserted 49 development predictions after duplicate suppression. The remaining rows inserted 50. None justified automatic promotion. These are exploratory replays using earlier candidate measurements. The box proxy, alternate rankings and suppressed proposals never enter the reported detection totals.

Additional experiments tried rotating the body search by ±12 degrees and straightening a displaced stance. None of the first 20 rotated or upright candidates on the 70 focus photos gave a new match. [Hip alignment](hip_shape.py) gained 14 and lost four on development photos but gained three and lost four on reserved photos. Both remain outside inference.

## Reproduction and scope

From the latent_programs directory, run the focused controls and package the local runtime.

```sh
python3 -m unittest shared_vocab.test_{coverage,scene_checks,proposal_checks,tumbler_shape,junction_shape,softtoy_shape,quantize_outline,hip_shape,stroll_probe}
python3 -m shared_vocab.release runtime.zip
```

The audit reused earlier RGB measurements and repeated the new searches across all 4,932 photos. The first 2,000 have reduced inputs and another 2,932 have native images. Identifiers select records for processing and scoring. Inference receives arrays and prior inferred geometry. No reference mask, filename, external model or paid service supplied detections. Local CPU scans took about 186 seconds for cups and signals together and 123 seconds for toys on a shared machine. The separate tilted scans took about 883 and 846 seconds of wall time in parallel. The evidence scripts require the historical checkout, caches and local photos. The runtime can edit saved scenes independently of that dataset.

Fresh integrated checks in all three audit modes reproduced 84 of 84 cases including every change, both 35-photo groups and 44138. The JavaScript compiler accepted all 4,932 automatic scenes and the separately supplied controls. In 13 selected live encodings, all joint target identities agreed with integer audit replay. Seven full latents were identical and 11 agreed on the selected geometry. Two signal scenes differed in rounding, and other differences include foliage. Full live accuracy remains unmeasured.
