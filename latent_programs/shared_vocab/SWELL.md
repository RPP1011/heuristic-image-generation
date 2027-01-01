# Trains, freestanding keyboards, refrigerators and water

[Measurements](../run/shared_vocab/swell.json) · [Previous run](RELIEF.md) · [Audit protocol](COVERAGE.md)

Move a train and its measured windows should follow. Move one refrigerator door and the divider and adjacent door should stay in place. These operations use the same integer outlines and parent indices as every other scene. A successful edit checks the binding. It cannot establish that every part was recognized.

## Full inventory

The same-class one-to-one audit covers 33,078 non-crowd instances across 4,932 local COCO photographs. Each overlap threshold is 0.50. Joint credit requires the same prediction to match the same reference in the box and visible-mask assignments. Precision includes all 2,046 individual-object proposals. We have repeatedly used these photographs to design and tune the rules, including inspecting errors against the references. These figures describe development performance. Performance on new photographs remains unknown.

| Test | Previous hits | Current hits | Recall | Precision | Hits after integer replay |
| --- | ---: | ---: | ---: | ---: | ---: |
| Box | 1,255 | 1,291 | 3.90% | 63.10% | 1,284 |
| Visible mask | 1,117 | 1,153 | 3.49% | 56.35% | 1,149 |
| Both | 1,031 | 1,067 | 3.23% | 52.15% | 1,064 |

All 36 new object proposals passed both tests and all previous matches were retained. Of those 36, 25 were in previously unnamed photos. A further 15 previously unnamed photos acquired only a water region and 12 of those passed the boundary review. The visible labels still leave 2,641 photos unnamed, containing 15,642 annotated objects. Only 836 photos have any joint hit. In 73 photos, every individual COCO instance matched without extra individual predictions. Many other parts or surfaces can be missing even in these photos.

Of 32,011 missed instances, 9,320 have a class with no output in this inventory. Another 19,419 have no same-class candidate in that photo. A further 3,209 have a candidate but fail the location or count test, and 63 have only an experimental candidate. Rounding to the saved integer geometry loses 12 joint matches and gains nine others. Use the saved geometry to evaluate decoder behavior.

In the original 35 photos the result rose from 36 to 38 joint hits out of 240 objects. There are 42 box hits and 39 mask hits. The 441 additional review regions still have 32 matches. In particular, train 36768 still lacks individually recognized freight cars and a cargo door. Refrigerator 65358 lacks the note on its door. A separate 24-photo audit went from six to seven matches out of 239. In 91712, the near water region passes with 0.6881 overlap while a separate far region remains absent. Across the 331 crowds, the group search makes three proposals with one box match and zero mask matches. Supplied references, manual review regions, and detections of individual members provide no group detection credit.

## Changes under controlled perturbations

Each rule was tested on the full inventory. The first four columns count isolated proposals, with the transformations applied to the grayscale image whose long edge is 160 pixels. The last column shows integrated joint hits on unmodified photographs. The water row is a separate coarse footprint check on all proposed surfaces.

| Search | Original | Reflected | Mild blur | 10% brighter | Original matches |
| --- | ---: | ---: | ---: | ---: | ---: |
| Trains | 18 | 18 | 16 | 18 | 18 of 188 |
| Keyboards | 10 | 9 | 6 | 8 | 10 of 157 |
| Refrigerators | 8 | 8 | 7 | 8 | 8 of 179 |
| Water | 52 | 48 | 21 | 44 | 42 of 52 proposals |
| Boats | 3 | 3 | 2 | 2 | 2 of 3 proposals |

A count can hide substitutions. Increasing brightness drops the train in 100918 and adds one in 100063. The train search localized 42 window patches across six photographed trains, and eight undercarriages. The keyboards have 294 individually editable keycap estimates. The refrigerator fits have eight pairs of doors, eight dividers, and a single adjacent panel. These counts describe inferred parts. COCO object matches alone cannot validate them. In 31566 the outer outline also encloses an appliance above the adjacent panel.

We verified five edits by checking every transform before and after the change. Lifting the train in 54562 moved its eight fitted windows and the undercarriage. Moving the refrigerator in 65358 affected both doors and the divider. In 31566, moving the upper door alone left the other door, divider and neighboring panel fixed. In 21313, the keyboard and all 25 keycaps moved together while the cat above the keyboard had no geometry at all. The water in 99734 could be moved directly. Its fishing boat remains missing.

## Reading and editing the latent

This control bypasses perception. Move the train 16 units right and eight down. Its window should move by the same amount. The distant sky should stay fixed. Delete the window's parent field and repeat the edit. Now the window stays fixed too.

```python
from shared_vocab.library import Library

lib = Library()
z = {"vocabulary": lib.version, "instances": [], "structure": {"pieces": [
    {"role": "sky", "form": "panel", "outline": [0,0,256,0,256,120,0,120]},
    {"role": "train", "form": "metal",
     "outline": [24,60,218,96,218,154,24,196]},
    {"role": "train_window", "form": "navy", "parent": 1,
     "outline": [48,90,88,96,88,122,48,124]},
]}}
before = lib.expand(z)
after = lib.expand(lib.edit(z, "train", move=[16,8]))
```

## Where the visual rules work

The [train rule](rail_shape.py) checks how roof, body and track edges converge. It measures a supported sill on passenger cars and texture under the car and upright seams on freight cars. Glazing has its own evidence. Removing one window from a synthetic row of nine leaves eight detections and a gap. The freight train in 36768 has no inferred window. Strong perspective helps here. Front views and distant trains remain difficult.

The [key search](key_shape.py) uses a projected lattice and checks the edge of its casing. A key row alone often belongs to a laptop, a slatted surface or an oven rack. The rule measures up to 32 local key patches and cannot determine their legends. In 81033, a photograph of a printed keyboard passes the COCO test. Distinguishing a depiction from a physical keyboard remains unresolved. Key centers, particularly along highlighted edges, can land in gaps.

The [refrigerator search](pantry_shape.py) fits both ends of a narrow gap, follows the outer rails and checks support above and below the seam. In 31566 the first fit included only the right doors. Looking for a parallel panel that shares the boundaries extends the housing. This can still confuse an adjacent cabinet with part of an appliance. Open doors and side-by-side layouts generally fail. A diagnostic using the 179 annotated instances after inference found 114 large enough for the search, 27 with a wide horizontal seam in roughly the right place and 19 with strong paired sides. The annotations do not supply proposals.

## Water and fine detail

Blurring the images reduced the median crest reversal statistic in the 33 earlier water regions from 88.5 to 46. The median direction measure barely changed, from 172 to 171. With the original band votes held fixed, blurred patches passed the interval test in eight cases. Replacing just the reversal measurement with its original value recovered 32. Using the blurred votes as well left three intervals and just one final surface. The diagnostic restores evidence from the original picture and earns no detection credit.

The new [supplementary search](swell_shape.py) runs only after the original search declines. It compares adjacent vertical profiles at spacings of one, two and four pixels. Scores are computed over ten bands, with cell averages, variation and evidence from neighboring bands. Broad support across columns guards against isolated lines. Early candidates included baseball fields and runways. Long straight edges, regular bars, or an overly smooth strip can veto a candidate. If neighboring columns agree but the finest crest changes are weak, a separate check restores contrast with two Laplacian steps and runs the original test again. The boat search uses the original grayscale image and the chosen interval. No image samples enter the latent.

The [fit](measure_swell.py) combines the [original 245 photographs](../run/shared_vocab/ripple_fit.json) with [144 more](../run/shared_vocab/swell_marks.json) selected from high preliminary responses on original or blurred development images. The latter exclude the original 35, the previous fit and both earlier water check lists. Each mark is an approximate vertical interval in tenths, or a dash for no clear water. There are 124 positive examples among 389 photographs. Each photograph contributes its original and two softened views with Gaussian standard deviations 0.54 and 0.94. The [200 integer threshold votes](../run/shared_vocab/swell_votes.json) occupy 10,089 bytes in JSON. Only the tests and shared image measurements are used at inference.

Three agents independently [reviewed 60 photos](../run/shared_vocab/ripple_swell.json), each marking 20 with a ruler and no prediction overlays. The selection includes 22 positive or alternate responses, 12 high-ranking controls and 26 other controls. The review covers all 19 new positive detections. Some images occur in the fit, and the sample is enriched for strong responses. Shallow wash, surf, reflections and diagonal beaches make the edge estimates uncertain. Use the outside-fit subset in the [water audit](audit_ripple.py) to distinguish repeated examples. This is a coarse estimate of the surface behind foreground objects. It is separate from COCO visible masks.

Reviewers marked 32 of the 60 as containing water. All 19 proposed surfaces were in those 32 photos. Fourteen of the 19 passed the 0.50 footprint test, including four of eight predictions outside the fit. Among 38 outside-fit photos, 13 had marked water. The other nine marked surfaces were missed or poorly localized. One photo, 3365, was also in the previous 60-photo review. For the 52 total predictions the aggregate counts each photograph once. The new and old marks agree on 3365. In 91712 the single full-width surface has only 0.372 overlap against the broad review band. The narrower foreground patch in the separate omissions audit accounts for the different result there.

Of the original 33 detections, the previous search retained only one under mild blur (a 3 by 3 Gaussian with standard deviation 0.65). The combined search retained 18, plus three of the 19 new ones. Twenty of those 21 passed the footprint check. Quarter-turning all 4,932 photographs produced no surface. The sideways test checks directional bias and cannot establish that other false positives are absent. The new rule is still sensitive to scale and cannot describe a shoreline or multiple disjoint water regions with a single quadrilateral.

## Reproduce the checks

From `latent_programs/` with the image caches described in [the audit procedure](COVERAGE.md#reproduce-the-audit), run the following. The rule tests only require the packaged weights.

```sh
python3 -B -m shared_vocab.measure_swell /tmp/repeated_votes.json
cmp /tmp/repeated_votes.json run/shared_vocab/swell_votes.json
python3 -B -m unittest shared_vocab.test_swell_shape shared_vocab.test_ripple_shape shared_vocab.test_rail_shape shared_vocab.test_key_shape shared_vocab.test_pantry_shape
python3 -B -m shared_vocab.audit_ripple "$AUDIT"
python3 -B -m shared_vocab.accuracy "$AUDIT"
```

The integrated pass re-encoded 327 potentially affected photographs, including prior keyboard proposals and every possible newly selected water band. It reused unchanged scene records for the rest. Independent fresh runs on 157 photographs reproduced the three audit modes. JavaScript validated all 7,770 automatically named bindings and the 33,850 supplied reference bindings in separate archives.

The full image observer and the fixed audit pipeline agreed exactly on 14 of the 18 example latents. They agreed on the set of roles in 16. The observer added a canopy in 90057 and 100918, and anonymous panel proposals differed in 91712 and 96222. This discrepancy matters when replaying a specific photograph. Use the saved automatic latent to reproduce an audit edit.

The combined water search with hull checks took about 100 seconds for one full unmodified sweep on one worker sharing a four-core machine with other jobs. The 389-photo fit reproduced all 200 votes byte for byte. All work ran locally with OpenCV, NumPy and the shared scene runtime. No frozen model or paid service was used.
