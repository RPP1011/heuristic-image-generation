# Walls, floors and ceilings

[Full counts](../run/shared_vocab/planes.json) · [Previous pass](OBJECTS.md) · [Object scoring](COVERAGE.md)

The rule-based encoder added 577 editable outlines in 479 photos. On 700 photos held out of the room fit, it matched **27 of 227** independently marked surfaces, up from **6**. Of the 78 additions in this review, 21 passed. This is still unreliable, especially for walls interrupted by windows, cabinets and people.

## What a match means

Two agents inspected shuffled sets of 350 photos each without predictions or existing annotations. They marked 227 broad room surfaces in 140 images. Small and ambiguous regions are incomplete. The [review file](../run/shared_vocab/plane_review.json) includes empty entries for the other 560. It uses the same ten-division coordinates as the fitting marks. A four-number region gives left, top, right and bottom. Longer lists are polygon coordinates in alternating x, y order.

The score requires the right role and one-to-one intersection over union of at least 0.50 at input resolution. It compares each surface's own footprint before foreground occlusion, as several layers can contribute at one point. Object evaluation uses visible masks separately. All unmatched surface predictions count against the reported precision, even if the reviewer may have missed that surface.

| Surface | Review marks | Prior matches / predictions | Current matches / predictions | Recall | Precision |
| --- | ---: | ---: | ---: | ---: | ---: |
| Wall | 142 | 6 / 32 | 16 / 77 | 11.27% | 20.78% |
| Floor | 62 | 0 / 1 | 7 / 24 | 11.29% | 29.17% |
| Ceiling | 23 | 0 / 0 | 4 / 10 | 17.39% | 40.00% |
| Total | 227 | 6 / 33 | 27 / 111 | 11.89% | 24.32% |

The integer latent also scored 27 matches. Replacing just the new outlines with horizontal strips of approximately equal area and the same vertical centroid reduced their matches from 21 to 13. The difference came from walls and floors. Both variants matched four ceilings. Of the 57 unmatched additions, 30 had a mark of the same class elsewhere or overlapping insufficiently, and 27 had no mark of that class. COCO 96315 is a clear error where the edges of outdoor buildings enclosed a patch of sky.

## What the encoder learned

Three agents marked 456 walls, 198 floors and 78 ceilings in 480 of 1,965 fitting photos. The remaining fitting photos provide negative examples, which can include missed surfaces. The split excludes the original 35. Nine of the 26 previous priority photos were in the fit. The separate review excludes the fitting set, the original 35 and that priority group. Other detectors have been developed using these photos, so the review tests transfer of this addition only.

[The offline fit](measure_planes.py) learns scene votes and short decision trees from structural measurements and the [fitting marks](../run/shared_vocab/plane_marks.json). The measurements cover line directions, edge continuity, texture changes and the ends of vertical supports. The scene votes combine a regularized linear score with threshold tests. Each local decision uses 120 trees of at most six leaves. The exported [checks and weights](../run/shared_vocab/plane_votes.json) occupy 262,676 bytes. No image identifiers, masks, external pretrained models or photo lookups enter inference.

[The detector](plane_shape.py) tests the whole grayscale frame before computing local votes on a 12 by 12 grid. It interpolates those votes, joins small gaps and traces connected components. Floor candidates must reach the bottom and ceiling candidates the top. The rule retains at most one new contour per surface type with at most 12 vertices. An existing same-role piece blocks an addition. Strong outdoor evidence and overlap with large foreground pieces can also suppress a proposal.

Each accepted contour becomes a piece behind the existing objects. Parent indices move with the old pieces. The forms wood and plaster are shared rendering defaults. The detector does not establish the material. Motion checks on five examples moved only the selected floor, wall or ceiling. In 1573 the floor moved left while the stove, its door, control panel and four knobs stayed fixed.

## Why 200 surfaces are still missing

I replayed the fit on the review photos and compared the local candidates before and after each filter. The diagnostic allows all components at the same local cutoffs, keeps existing geometry and recomputes one-to-one assignments. Only the final accepted pieces count as predictions.

| First limitation | Wall | Floor | Ceiling | Total |
| --- | ---: | ---: | ---: | ---: |
| No connected component fits the mark | 96 | 45 | 12 | 153 |
| Scene check rejects a usable component | 26 | 8 | 7 | 41 |
| Local checks or component choice lose a match | 3 | 2 | 0 | 5 |
| Prior geometry blocks a match | 1 | 0 | 0 | 1 |

The largest loss happens during region construction. A useful next test is to trace separate planes around openings and terminate them at supported corners. In the fitting trial an edge-sensitive graph cut changed the number of wall matches by one at the selected cutoff and made no gain for ceilings. It was omitted from inference.

## Effect on the full collection

The encoder added 289 walls, 189 floors and 99 ceilings. Photos without a visible name fell from 2,076 to **1,803**. Of 273 newly named photos, 153 were in the fit. Of the 39 in the separate review, only 11 had a verified new surface match. A reduction in blank photos can hide labeling errors.

* Individual COCO results stayed at 1,376 joint matches from 2,514 predictions against 33,078 references, giving 4.16% recall and 54.73% precision. Integer JSON replay matched 1,368. No previous match was lost. Only 82 photos have all evaluated individual instances correct with no extra object prediction.
* The original 35 still have 39 of 240 individual objects. Supplemental matches rose from 42 to 44 of 441. The floors in 1573 and 63648 scored 0.81 and 0.54. The ceiling in 55398 extended over a panel and failed.
* On the separate 24 busy photos, supplemental matches rose from 7 to 9 of 239. The ceilings in 13417 and 94925 matched. In the previous 26 lowest-coverage photos, 13417 and 93894 gained names. The encoder still missed all 753 evaluated individual objects there.
* The 331 groups remain separate. Two have at least half their area covered. This is an overlap check and does not establish complete group recognition.
* An alternate umbrella search covering wider arches and more tilts found eight of 67 priority boxes among its first 32 candidates per photo, just one among the first five and none at rank one. These are exploratory box results. No proposals from that experiment reached the latent.

## Checks and replay

The scene and local checks produced identical proposals on a second pass through all 4,932 input frames. A fresh end-to-end run reproduced all three modes on 162 photos, including the original 35 and the previous priority group. Both archives compiled for all 4,932 photos. The full-resolution Observer path returned identical latents in 6 of 18 example comparisons. Three had extra canopy or curtain labels and the rest of the differences involved geometry or other latent details. All 18 retained their surface roles. None of 240 flat, striped, checkerboard, ring, noise or shuffled controls produced a proposal.

On the separate 700 photos, 95 raw proposals preceded the checks against prior geometry. After reflecting the input and mapping the result back, 93 proposals retained the same class and at least 0.50 overlap. Inverting intensity preserved 92. Reducing contrast to 72% yielded 118 proposals, of which 75 matched the originals. Consistency measures sensitivity to a transformation, independent of correctness.

The evidence archive includes review sheets for each surface. Cyan marks automatic additions, orange marks the review polygons, and a dash indicates no corresponding mark. The sheets include every new prediction in the 700-photo review.

Run from the latent_programs directory with the local photo cache available for fitting. The review step needs just the two automatic archives and the review records.

```sh
python3 -B -m shared_vocab.measure_planes --workers 2 /tmp/plane_votes.json
python3 -B -m shared_vocab.audit_planes /workspace/selection/objects/automatic.zip /workspace/selection/planes/automatic.zip /tmp/plane_report.json
python3 -B -m unittest shared_vocab.test_plane_shape
```
